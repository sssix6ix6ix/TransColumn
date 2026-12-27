package org.apache.iceberg.deletes;

import java.io.File;
import java.util.List;

/** Verify each DV independently against the expected visible physical row numbers. */
public class CheckPositions {
  public static void main(String[] args) throws Exception {
    var output = new File(args[0]);
    var expected = List.of(List.of(0L, 2L, 3L), List.of(1L, 3L, 4L));
    var rows = List.of(0L, 1L, 2L, 3L, 4L, 5L);
    for (int i = 0; i < 2; i++) {
      var uri = "file:///transcolumn-dv-test/" + (i == 0 ? "a" : "b") + ".parquet";
      var index = CheckVisible.read(output, uri, 2);
      var visible = CheckVisible.visibleRows(rows, index);
      if (index.cardinality() != 3 || !visible.equals(expected.get(i))) {
        throw new AssertionError("Unexpected DV for " + uri);
      }
      System.out.println(uri + " visible " + visible + " OK");
    }
  }
}
