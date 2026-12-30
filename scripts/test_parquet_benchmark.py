"""Run after building the release CLI, parquet_rewrite and parquet_encoding."""
import itertools
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT = Path(__file__).with_name("parquet-check.py")
CONTROL = SCRIPT.resolve().parents[1] / "target/release/examples/parquet_encoding"


def reports(*args):
    output = subprocess.check_output([sys.executable, SCRIPT, *args], text=True)
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


class BenchmarkReports(unittest.TestCase):
    def check_sample(self, report):
        self.assertEqual(report["samples"], [report["median"]])
        sample = report["median"]
        self.assertGreater(sample["seconds"], 0)
        self.assertGreaterEqual(sample["cpu_seconds"], 0)
        self.assertGreater(sample["peak_rss_bytes"], 0)
        self.assertGreater(sample["output_bytes"], 0)
        return sample

    def test_conversion_timers(self):
        # The last row must form a second, partial group in all three paths.
        results = reports("--runs", "1", "--rows", "122881")
        tools = ["transcolumn", "pyarrow", "pyarrow_stream"]
        self.assertCountEqual(
            [(r["tool"], r["data_page_version"], r["dictionary"]) for r in results],
            itertools.product(tools, ["1.0", "2.0"], [False, True]),
        )
        for result in results:
            sample = self.check_sample(result)
            self.assertGreater(sample["conversion_seconds"], 0)
            self.assertLessEqual(sample["conversion_seconds"], sample["seconds"])

    def test_orc_direct_reports_length_cost_and_reuse(self):
        results = reports("--orc-runs", "1", "--rows", "20003")
        self.assertCountEqual([r["tool"] for r in results], ["transcolumn", "pyarrow"])
        for result in results:
            sample = result["median"]
            self.assertEqual(result["samples"], [sample])
            self.assertGreater(sample["conversion_seconds"], 0)
            if result["tool"] == "transcolumn":
                self.assertGreater(sample["reused_bytes"], 0)
                self.assertGreater(sample["length_seconds"], 0)
                self.assertLessEqual(sample["length_seconds"], sample["conversion_seconds"])

    def test_whole_groups_use_process_timers(self):
        results = reports("--group-runs", "1")
        tools = ["merge", "compact", "duckdb", "duckdb-v2", "duckdb-v2-no-dict",
                 "parquet-rs", "rust-id", "rust-all"]
        self.assertCountEqual(
            [(r["tool"], r["group_rows"]) for r in results],
            itertools.product(tools, [8192, 131072]),
        )
        for result in results:
            sample = self.check_sample(result)
            self.assertNotIn("conversion_seconds", sample)
            self.assertEqual(result["codec"], "snappy")
            self.assertEqual(result["warmup_runs"], 1)
            self.assertEqual(result["rows"], 1048576)
            self.assertEqual(result["rows_per_file"], 262144)
            self.assertEqual(len(result["input_file_bytes"]), 4)
            self.assertEqual(sum(result["input_file_bytes"]), result["input_bytes"])
            for key in ("python", "pyarrow", "duckdb", "rustc", "transcolumn", "parquet_rs"):
                self.assertTrue(result["versions"][key])
            columns = result["columns"]
            params = result["parameters"]
            self.assertEqual(set(columns), {"i", "category", "payload"})
            self.assertLess(sum(col["bytes"] for col in columns.values()), sample["output_bytes"])
            for col in columns.values():
                self.assertGreater(col["bytes"], 0)
                self.assertTrue(col["encodings"])
            tool = result["tool"]
            if tool in ("merge", "compact"):
                self.assertEqual(columns, result["input_columns"])
            if tool in ("rust-id", "rust-all"):
                self.assertIn("DELTA_BINARY_PACKED", columns["i"]["encodings"])
                self.assertEqual((params["i"]["block_size"], params["i"]["mini_blocks"]), (1024, 4))
            if tool == "rust-id":
                self.assertEqual(params["copy"], ["category", "payload"])
                for name in params["copy"]:
                    self.assertEqual(columns[name], result["input_columns"][name])
            if tool == "rust-all":
                self.assertIn("DELTA_BINARY_PACKED", columns["category"]["encodings"])
                category = params["category"]
                self.assertEqual((category["block_size"], category["mini_blocks"]), (128, 1))
                self.assertEqual(set(columns["payload"]["encodings"]), {"PLAIN", "RLE"})
            if tool.startswith("duckdb"):
                self.assertEqual(params["threads"], 1)
                self.assertEqual(params["copy_options"], {
                    "duckdb": "default", "duckdb-v2": "PARQUET_VERSION 'v2'",
                    "duckdb-v2-no-dict": "PARQUET_VERSION 'v2', DICTIONARY_SIZE_LIMIT 0",
                }[tool])
                if tool == "duckdb-v2-no-dict":
                    for col in columns.values():
                        self.assertFalse(any("DICTIONARY" in e for e in col["encodings"]))

    def test_partial_rewrite_checks_dictionary_and_data_in_later_groups(self):
        benchmark = runpy.run_path(str(SCRIPT))
        with tempfile.TemporaryDirectory() as tmp:
            source, output = (Path(tmp) / name for name in ("source.parquet", "output.parquet"))
            table = pa.table({"i": range(256), "category": [1, None, 2, 3] * 64, "payload": range(256)})
            pq.write_table(table, source, row_group_size=128, compression="snappy")
            command = [CONTROL, "id", output, source]
            subprocess.run(command, check=True)
            original = output.read_bytes()
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(output.read_bytes(), original)
            meta = pq.read_metadata(output)
            args = ({source: pq.read_metadata(source)}, output, meta, [1, 2])
            benchmark["check_copied"](*args)
            for offset in (meta.row_group(1).column(1).dictionary_page_offset,
                           meta.row_group(1).column(2).data_page_offset):
                modified = bytearray(original)
                modified[offset] ^= 1
                output.write_bytes(modified)
                with self.assertRaisesRegex(ValueError, "changed bytes in group 1"):
                    benchmark["check_copied"](*args)

    def test_layout_rejects_empty_missing_and_wrong_block_size(self):
        table = pa.table({"i": range(256), "category": range(256), "payload": range(256)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.parquet"
            for data, expected in [(table.slice(0, 0), "empty benchmark file"),
                                   (table.select(["i"]), "expected three columns"),
                                   (table, "wrong delta layout")]:
                # PyArrow uses different blocks even though the footer says DELTA_BINARY_PACKED.
                pq.write_table(data, path, use_dictionary=False, data_page_version="1.0",
                               column_encoding="DELTA_BINARY_PACKED")
                result = subprocess.run([CONTROL, "--check", "all", path], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn(expected, result.stderr)


if __name__ == "__main__":
    unittest.main()
