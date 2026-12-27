// Run separately from Cargo. Package access is needed for Iceberg's bitmap implementation.
package org.apache.iceberg.deletes;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.stream.LongStream;
import org.apache.hadoop.conf.Configuration;
import org.apache.iceberg.FileFormat;
import org.apache.iceberg.FileMetadata;
import org.apache.iceberg.Files;
import org.apache.iceberg.MetadataColumns;
import org.apache.iceberg.PartitionSpec;
import org.apache.iceberg.puffin.Blob;
import org.apache.iceberg.puffin.Puffin;
import org.apache.iceberg.puffin.StandardBlobTypes;
import org.apache.spark.sql.delta.actions.DeletionVectorDescriptor;
import org.apache.spark.sql.delta.deletionvectors.RoaringBitmapArray;
import org.apache.spark.sql.delta.deletionvectors.RoaringBitmapArrayFormat;
import org.apache.spark.sql.delta.storage.dv.DeletionVectorStore;
import org.apache.spark.sql.delta.storage.dv.HadoopFileSystemDVStore;
import scala.Option;

public class Generate {
  static final UUID ID = UUID.fromString("00000000-0000-4000-8000-000000000056");
  static final String FILE = "deletion_vector_" + ID + ".bin";
  static final long[][] ROWS = {
    {}, {0, 2, 65536, 4294967295L, 4294967296L, 4294967303L, 4294967304L},
    LongStream.range(100, 132).toArray()
  };

  static Map<String, Object> descriptor(DeletionVectorDescriptor dv) {
    var fields = new LinkedHashMap<String, Object>();
    fields.put("storageType", dv.storageType());
    fields.put("pathOrInlineDv", dv.pathOrInlineDv());
    if (dv.offset().isDefined()) fields.put("offset", dv.offset().get());
    fields.put("sizeInBytes", dv.sizeInBytes());
    fields.put("cardinality", dv.cardinality());
    return fields;
  }

  public static void main(String[] args) throws Exception {
    var dir = Path.of(args[0]);
    var delta = dir.resolve(FILE);
    var iceberg = dir.resolve("dv.puffin").toFile();
    var conf = new Configuration();
    conf.set("fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem");
    var store = new HadoopFileSystemDVStore(conf);
    var path = store.pathWithFileSystem(new org.apache.hadoop.fs.Path(delta.toUri()));
    var descriptors = new ArrayList<Map<String, Object>>();
    try (var writer = store.createWriter(path);
         var puffin = Puffin.write(Files.localOutput(iceberg)).build()) {
      for (int i = 0; i < ROWS.length; i++) {
        var spark = new RoaringBitmapArray();
        var index = new BitmapPositionDeleteIndex();
        for (long row : ROWS[i]) {
          spark.add(row);
          index.delete(row);
        }
        var payload = spark.serializeAsByteArray(RoaringBitmapArrayFormat.Portable());
        int count = ROWS[i].length;
        var range = writer.write(payload);
        var offset = Option.<Object>apply(range.offset());
        var external = i == 1
            ? DeletionVectorDescriptor.onDiskWithAbsolutePath(
                "file:///table/" + FILE, range.length(), count, offset, Option.empty())
            : DeletionVectorDescriptor.onDiskWithRelativePath(
                ID, "", range.length(), count, offset, Option.empty());
        descriptors.add(descriptor(external));
        var inline = i == 0 ? DeletionVectorDescriptor.EMPTY()
            : DeletionVectorDescriptor.inlineInLog(payload, count);
        if (count > 0 && !Arrays.equals(inline.inlineData(), payload)) {
          throw new AssertionError("Delta inline " + i);
        }
        descriptors.add(descriptor(inline));

        var properties = new LinkedHashMap<String, String>();
        properties.put("referenced-data-file", "file:///table/" + i + ".parquet");
        properties.put("cardinality", Integer.toString(count));
        puffin.write(new Blob(StandardBlobTypes.DV_V1,
            List.of(MetadataColumns.ROW_POSITION.fieldId()), -1, -1, index.serialize(),
            null, properties));
      }
    }
    new ObjectMapper().writerWithDefaultPrettyPrinter()
        .writeValue(dir.resolve("delta.json").toFile(), descriptors);
    verify(delta, iceberg, descriptors);
  }

  // Read each writer's framed records with the other implementation.
  static void verify(Path delta, java.io.File iceberg, List<Map<String, Object>> descriptors)
      throws Exception {
    var bytes = java.nio.file.Files.readAllBytes(delta);
    try (var reader = Puffin.read(Files.localInput(iceberg)).build()) {
      int i = 0;
      for (var entry : reader.readAll(reader.fileMetadata().blobs())) {
        var buffer = entry.second();
        var frame = new byte[buffer.remaining()];
        buffer.get(frame);
        var stream = new DataInputStream(new ByteArrayInputStream(frame));
        var data = DeletionVectorStore.readRangeFromStream(stream, frame.length - 8);
        var positions = RoaringBitmapArray.readFrom(data).toArray();
        if (!Arrays.equals(positions, ROWS[i])) throw new AssertionError("Spark " + i);

        var dv = descriptors.get(2 * i);
        int start = (int) dv.get("offset");
        int size = (int) dv.get("sizeInBytes") + 8;
        var file = FileMetadata.deleteFileBuilder(PartitionSpec.unpartitioned()).ofPositionDeletes()
            .withPath("test.puffin").withFormat(FileFormat.PUFFIN).withFileSizeInBytes(bytes.length)
            .withReferencedDataFile(entry.first().properties().get("referenced-data-file"))
            .withContentOffset(start).withContentSizeInBytes(size).withRecordCount(ROWS[i].length)
            .build();
        var index = PositionDeleteIndex.deserialize(Arrays.copyOfRange(bytes, start, start + size), file);
        var rows = LongStream.builder();
        index.forEach(rows::add);
        if (!Arrays.equals(rows.build().toArray(), ROWS[i])) throw new AssertionError("Iceberg " + i);
        i++;
      }
      if (i != ROWS.length) throw new AssertionError("Missing blobs");
    }
  }
}
