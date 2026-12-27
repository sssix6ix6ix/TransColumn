package org.apache.iceberg.deletes;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.DataInputStream;
import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.LongStream;
import org.apache.iceberg.FileFormat;
import org.apache.iceberg.FileMetadata;
import org.apache.iceberg.Files;
import org.apache.iceberg.PartitionSpec;
import org.apache.iceberg.io.CloseableIterable;
import org.apache.iceberg.puffin.Puffin;
import org.apache.spark.sql.delta.deletionvectors.RoaringBitmapArray;
import org.apache.spark.sql.delta.storage.dv.DeletionVectorStore;

/** Compare the rows selected by Delta Spark and Iceberg from the Rust test outputs. */
public class CheckVisible {
  static PositionDeleteIndex read(File output, String uri, int expectedCount) throws Exception {
    try (var reader = Puffin.read(Files.localInput(output)).build()) {
      var all = reader.fileMetadata().blobs();
      if (all.size() != expectedCount) throw new AssertionError("Unexpected DV count");
      var blobs = all.stream()
          .filter(b -> uri.equals(b.properties().get("referenced-data-file"))).toList();
      if (blobs.size() != 1) throw new AssertionError("Expected a single DV");
      var blob = blobs.get(0);
      if (!blob.type().equals("deletion-vector-v1")) {
        throw new AssertionError("Incorrect blob type for " + uri);
      }
      var file = FileMetadata.deleteFileBuilder(PartitionSpec.unpartitioned())
          .ofPositionDeletes().withPath(output.toURI().toString()).withFormat(FileFormat.PUFFIN)
          .withFileSizeInBytes(output.length()).withReferencedDataFile(uri)
          .withContentOffset(blob.offset()).withContentSizeInBytes(blob.length())
          .withRecordCount(Long.parseLong(blob.properties().get("cardinality"))).build();
      var buffer = reader.readAll(blobs).iterator().next().second();
      var bytes = new byte[buffer.remaining()];
      buffer.get(bytes);
      return PositionDeleteIndex.deserialize(bytes, file);
    }
  }

  static List<Long> visibleRows(List<Long> rows, PositionDeleteIndex iceberg) throws Exception {
    var actual = new ArrayList<Long>();
    try (var visible = Deletes.filterDeleted(
        CloseableIterable.withNoopClose(rows), iceberg::isDeleted, new DeleteCounter())) {
      visible.forEach(actual::add);
    }
    return actual;
  }

  public static void main(String[] args) throws Exception {
    var descriptors = new ObjectMapper().readTree(new File(args[0], "delta.json"));
    var sidecar = new File(args[0], Generate.FILE);
    for (int i = 0; i < Generate.ROWS.length; i++) {
      var desc = descriptors.get(2 * i);
      RoaringBitmapArray delta;
      try (var in = new DataInputStream(java.nio.file.Files.newInputStream(sidecar.toPath()))) {
        in.skipNBytes(desc.get("offset").asLong());
        var payload = DeletionVectorStore.readRangeFromStream(in, desc.get("sizeInBytes").asInt());
        delta = RoaringBitmapArray.readFrom(payload);
      }
      var iceberg = read(new File(args[1], i + ".puffin"), "file:///table/" + i + ".parquet", 1);
      var deleted = LongStream.builder();
      iceberg.forEach(deleted::add);
      if (!Arrays.equals(delta.toArray(), deleted.build().toArray())) {
        throw new AssertionError("Different positions for file " + i);
      }

      // Full small files, plus windows covering all deletes in the sparse 64-bit example.
      List<Long> rows = new ArrayList<>();
      LongStream.range(0, 136).forEach(rows::add);
      if (i == 1) {
        LongStream.range(65534, 65539).forEach(rows::add);
        LongStream.range(4294967293L, 4294967305L).forEach(rows::add);
      }
      var expected = rows.stream().filter(pos -> !delta.contains(pos)).toList();
      var actual = visibleRows(rows, iceberg);
      if (!actual.equals(expected)) throw new AssertionError("Different visible rows for " + i);
      System.out.println(i + ".puffin: " + actual.size() + " visible rows OK");
    }
  }
}
