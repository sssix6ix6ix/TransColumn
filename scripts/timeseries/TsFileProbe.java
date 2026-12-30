import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.util.HexFormat;

import org.apache.tsfile.encoding.decoder.DeltaBinaryDecoder.LongDeltaDecoder;
import org.apache.tsfile.encoding.decoder.DoublePrecisionDecoderV2;
import org.apache.tsfile.encoding.encoder.DeltaBinaryEncoder.LongDeltaEncoder;
import org.apache.tsfile.encoding.encoder.DoublePrecisionEncoderV2;

class TsFileProbe {
    // Reuse both encoders after flush, but always read the serialized streams from scratch.
    private final LongDeltaEncoder times = new LongDeltaEncoder();
    private final DoublePrecisionEncoderV2 values = new DoublePrecisionEncoderV2();

    private void page(String line) throws IOException {
        var timeBytes = new ByteArrayOutputStream();
        var valueBytes = new ByteArrayOutputStream();
        String[] fields = line.split(" ");
        for (int i = 0; i < fields.length; i += 2) {
            times.encode(Long.parseLong(fields[i]), timeBytes);
            long bits = Long.parseUnsignedLong(fields[i + 1], 16);
            values.encode(Double.longBitsToDouble(bits), valueBytes);
        }
        times.flush(timeBytes);
        values.flush(valueBytes);

        var time = ByteBuffer.wrap(timeBytes.toByteArray());
        var value = ByteBuffer.wrap(valueBytes.toByteArray());
        var td = new LongDeltaDecoder();
        var vd = new DoublePrecisionDecoderV2();
        var hex = HexFormat.of();
        System.out.println(hex.formatHex(time.array()) + " " + hex.formatHex(value.array()));
        // Keep the streams independent so a premature value terminator is observable.
        while (td.hasNext(time)) {
            System.out.print(td.readLong(time) + " ");
        }
        System.out.println();
        while (vd.hasNext(value)) {
            System.out.print(hex.toHexDigits(Double.doubleToRawLongBits(vd.readDouble(value))) + " ");
        }
        System.out.println();
    }

    public static void main(String[] args) throws IOException {
        var probe = new TsFileProbe();
        var input = new BufferedReader(new InputStreamReader(System.in));
        for (String line; (line = input.readLine()) != null; ) {
            probe.page(line);
        }
    }
}
