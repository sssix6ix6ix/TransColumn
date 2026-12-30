import java.time.LocalDate;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.orc.OrcFile;
import org.apache.orc.storage.ql.exec.vector.LongColumnVector;

// Run in Java source-file mode with the Apache ORC tools uber jar on the classpath.
class OrcCalendarCheck {
    public static void main(String[] args) throws Exception {
        var options = OrcFile.readerOptions(new Configuration()).convertToProlepticGregorian(true);
        try (var file = OrcFile.createReader(new Path(args[0]), options);
             var rows = file.rows()) {
            var batch = file.getSchema().createRowBatch();
            if (!rows.nextBatch(batch) || batch.size != 1) {
                throw new AssertionError("expected one date");
            }
            var dates = (LongColumnVector) batch.cols[0];
            var date = LocalDate.ofEpochDay(dates.vector[0]);
            if (!date.equals(LocalDate.of(1500, 1, 1))) {
                throw new AssertionError("expected 1500-01-01, got " + date);
            }
        }
    }
}
