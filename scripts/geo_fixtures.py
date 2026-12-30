"""Round-trip a single GeoParquet 1.1 WKB column through GeoArrow IPC."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import geoarrow.pyarrow as ga
from geoarrow.pyarrow.io import read_geoparquet_table
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import CRS


# Mixed byte orders make a decode and re-encode visible. The line crosses
# the antimeridian only under the spherical interpretation.
WKB = [
    struct.pack(">BIdd", 0, 1, 123.25, -40.5),
    None,
    struct.pack("<BIdd", 1, 1, float("nan"), float("nan")),
    struct.pack("<BIIdddd", 1, 2, 2, 179, 25, -179, 25),
]
WKT = ["POINT (123.25 -40.5)", None, "POINT EMPTY", "LINESTRING (179 25, -179 25)"]
CRS84 = CRS("OGC:CRS84")
WGS84 = CRS("EPSG:4326")
MERCATOR = CRS("EPSG:3857")
PLANAR = ga.EdgeType.PLANAR
SPHERICAL = ga.EdgeType.SPHERICAL


def geometry_types(column):
    # Only ISO 2D Point and LineString. Check the header and exact length
    # without decoding coordinates. In particular, never copy EWKB with SRID.
    names = set()
    for value in column:
        if not value.is_valid:
            continue
        data = value.as_buffer()
        if len(data) < 5 or data[0] not in (0, 1):
            raise ValueError("invalid WKB header")
        order = "<" if data[0] else ">"
        kind, = struct.unpack_from(order + "I", data, 1)
        if kind == 1 and len(data) == 21:
            names.add("Point")
        elif kind == 2 and len(data) >= 9:
            count, = struct.unpack_from(order + "I", data, 5)
            if count == 1 or len(data) != 9 + 16 * count:
                raise ValueError("invalid LineString length")
            names.add("LineString")
        else:
            raise ValueError("expected 2D Point or LineString WKB")
    return sorted(names)


def require_match(crs, edges, target_crs, target_edges):
    # CRS equality includes axis order. No reprojection or relabelling.
    if crs != target_crs:
        raise ValueError("CRS change requires coordinate transformation")
    if edges not in (PLANAR, SPHERICAL) or edges != target_edges:
        raise ValueError("unsupported or changed edge model")
    if edges == SPHERICAL and (crs is None or not crs.is_geographic):
        raise ValueError("spherical edges require a known geographic CRS")


def write_parquet(path, column, **metadata):
    spec = {"encoding": "WKB", "geometry_types": geometry_types(column), **metadata}
    geo = {"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": spec}}
    table = pa.table({"geometry": column})
    # Avoid an embedded Arrow schema that could mask a broken geo footer.
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "geometry.parquet"
        with pq.ParquetWriter(staged, table.schema, store_schema=False) as writer:
            writer.add_key_value_metadata({"geo": json.dumps(geo)})
            writer.write_table(table, row_group_size=2)
        # Publish only after the footer is closed, without replacing an existing file.
        path.hardlink_to(staged)


def to_ipc(path, target_crs, target_edges):
    with pq.ParquetFile(path) as reader:
        table = reader.read()
        if (table.schema != pa.schema([("geometry", pa.binary())])
                or reader.schema.column(0).logical_type.type != "NONE"):
            raise ValueError("expected a single unannotated binary column")
    geo = json.loads(table.schema.metadata[b"geo"])
    if (geo["version"] != "1.1.0" or geo["primary_column"] != "geometry"
            or set(geo["columns"]) != {"geometry"}):
        raise ValueError("unexpected GeoParquet metadata")
    spec = geo["columns"]["geometry"]
    column = table["geometry"]
    if (set(spec) - {"encoding", "geometry_types", "edges", "crs"}
            or spec["encoding"] != "WKB" or sorted(spec["geometry_types"]) != geometry_types(column)):
        raise ValueError("unsupported GeoParquet column")
    crs_json = spec.get("crs", CRS84.to_json_dict())
    crs = None if crs_json is None else CRS.from_json_dict(crs_json)
    edges = {"planar": PLANAR, "spherical": SPHERICAL}.get(spec.get("edges", "planar"))
    require_match(crs, edges, target_crs, target_edges)
    wkb = ga.wkb().with_crs(crs_json).with_edge_type(edges)
    arrow = pa.table({"geometry": wkb.wrap_array(column)})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_file(sink, arrow.schema) as writer:
        writer.write_table(arrow)
    return sink.getvalue()


def to_parquet(ipc, path, target_crs, target_edges):
    with pa.ipc.open_file(ipc) as reader:
        table = reader.read_all()
    if table.column_names != ["geometry"]:
        raise ValueError("expected a single geometry column")
    column = table["geometry"]
    dtype = column.type
    if not isinstance(dtype, ga.WkbType) or dtype.storage_type != pa.binary():
        raise ValueError("expected geoarrow.wkb over Binary")
    crs_json = None if dtype.crs is None else dtype.crs.to_json_dict()
    crs = None if crs_json is None else CRS.from_json_dict(crs_json)
    require_match(crs, dtype.edge_type, target_crs, target_edges)
    storage = pa.chunked_array([chunk.storage for chunk in column.chunks], type=pa.binary())
    write_parquet(path, storage, crs=crs_json, edges=dtype.edge_type.name.lower())


def check_column(column, crs, edges):
    dtype = column.type
    actual = None if dtype.crs is None else CRS(dtype.crs.to_json_dict())
    if dtype.extension_name != "geoarrow.wkb" or actual != crs or dtype.edge_type != edges:
        raise ValueError("GeoArrow semantics changed")
    if [row for chunk in column.chunks for row in chunk.storage.to_pylist()] != WKB:
        raise ValueError("WKB bytes or validity changed")
    if ga.as_wkt(column).to_pylist() != WKT:
        raise ValueError("GeoArrow coordinates or empty geometry changed")


def reject(operation, *args):
    try:
        operation(*args)
    except ValueError:
        return
    raise ValueError(f"{operation.__name__} accepted an incompatible representation")


def check_publication(ipc, crs, edges, root):
    path = root / "retry.parquet"
    error = OSError("simulated write failure")
    with patch.object(pq.ParquetWriter, "write_table", side_effect=error):
        try:
            to_parquet(ipc, path, crs, edges)
        except OSError as exc:
            if exc is not error:
                raise
        else:
            raise ValueError("write failure was ignored")
    if path.exists():
        raise ValueError("failed write published a partial Parquet file")
    to_parquet(ipc, path, crs, edges)
    check_column(read_geoparquet_table(path)["geometry"], crs, edges)
    original = path.read_bytes()
    try:
        to_parquet(ipc, path, crs, edges)
    except FileExistsError:
        if path.read_bytes() != original:
            raise ValueError("existing output changed")
    else:
        raise ValueError("reused an occupied destination")


def check_geo():
    with TemporaryDirectory() as tmp, duckdb.connect(config={"threads": 1}) as db:
        rejected = Path(tmp) / "rejected.parquet"
        cases = [
            (CRS84, PLANAR, {}),
            (None, PLANAR, {"crs": None}),
            (MERCATOR, PLANAR, {"crs": MERCATOR.to_json_dict()}),
            (WGS84, PLANAR, {"crs": WGS84.to_json_dict()}),
            (WGS84, SPHERICAL, {"crs": WGS84.to_json_dict(), "edges": "spherical"}),
        ]
        for i, (crs, edges, metadata) in enumerate(cases):
            source = Path(tmp) / f"source-{i}.parquet"
            restored = Path(tmp) / f"restored-{i}.parquet"
            write_parquet(source, pa.array(WKB), **metadata)
            ipc = to_ipc(source, crs, edges)
            if i == 0:
                check_publication(ipc, crs, edges, Path(tmp))
            with pa.ipc.open_file(ipc) as reader:
                check_column(reader.read_all()["geometry"], crs, edges)
            to_parquet(ipc, restored, crs, edges)
            check_column(read_geoparquet_table(restored)["geometry"], crs, edges)

            # DuckDB recognizes the CRS but exposes both edge models as GEOMETRY.
            rows = db.read_parquet(str(restored)).project("ST_AsText(geometry), ST_CRS(geometry)")
            for (text, reference), expected in zip(rows.fetchall(), WKT, strict=True):
                actual = None if reference is None else CRS(reference)
                if text != expected or actual != crs:
                    raise ValueError("DuckDB coordinates, NULL or CRS changed")

            for other in (None, CRS84, WGS84, MERCATOR):
                if other != crs:
                    reject(to_ipc, source, other, edges)
                    reject(to_parquet, ipc, rejected, other, edges)
            if crs == WGS84:
                changed = PLANAR if edges == SPHERICAL else SPHERICAL
                reject(to_ipc, source, crs, changed)
                reject(to_parquet, ipc, rejected, crs, changed)
            if rejected.exists():
                raise ValueError("incompatible metadata left a partial output")

        projected = Path(tmp) / "projected.parquet"
        write_parquet(projected, pa.array(WKB), crs=MERCATOR.to_json_dict(), edges="spherical")
        reject(to_ipc, projected, MERCATOR, SPHERICAL)
        unsupported = Path(tmp) / "unsupported.parquet"
        write_parquet(unsupported, pa.array(WKB), edges="karney")
        reject(to_ipc, unsupported, CRS84, PLANAR)
        ewkb = struct.pack("<BIIdd", 1, 0x20000001, 4326, 1, 2)
        for invalid in [ewkb, b"", WKB[0][:-1], WKB[3] + b"\0"]:
            reject(geometry_types, pa.array([invalid]))
    print("GeoParquet WKB and GeoArrow IPC OK", flush=True)


if __name__ == "__main__":
    check_geo()
