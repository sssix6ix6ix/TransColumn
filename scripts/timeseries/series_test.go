package timeseries

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"math"
	"os/exec"
	"slices"
	"strings"
	"testing"

	"github.com/prometheus/prometheus/model/value"
	"github.com/prometheus/prometheus/tsdb/chunkenc"
)

type sample struct {
	ms   int64
	bits uint64
}

var series = []sample{
	{10, 0x3ff0000000000000}, // 1
	{12, 0x3ff0000000000001}, // 1 + 1 ULP
	{15, 0x3ff0000000000000},
	{18, 0x3ff0000000000000},
	{20, 0},
	{21, 0x8000000000000000}, // -0
	{10021, 1},               // smallest positive subnormal
	{10022, 0x7ff0000000000000},
	{110022, 0xfff0000000000000},
	{110023, value.NormalNaN},
	{1110023, value.StaleNaN},
	{1110024, 0x7ff8000000000042},
}

// Baseline: materialize pairs from a new reader before passing them to TsFile.
func prometheus(t testing.TB, want []sample) ([]byte, []sample) {
	chunk := chunkenc.NewXORChunk()
	a, err := chunk.Appender()
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range want {
		a.Append(s.ms, math.Float64frombits(s.bits))
	}
	data := bytes.Clone(chunk.Bytes())
	reader, err := chunkenc.FromData(chunkenc.EncXOR, data)
	if err != nil {
		t.Fatal(err)
	}
	it := reader.Iterator(nil)
	got := make([]sample, 0, len(want))
	for kind := it.Next(); kind != chunkenc.ValNone; kind = it.Next() {
		if kind != chunkenc.ValFloat {
			t.Fatalf("unexpected sample type %v", kind)
		}
		ms, v := it.At()
		got = append(got, sample{ms, math.Float64bits(v)})
	}
	if it.Err() != nil || !slices.Equal(got, want) {
		t.Fatalf("Prometheus got %#v, want %#v, error %v", got, want, it.Err())
	}
	return data, got
}

func BenchmarkPrometheus(b *testing.B) {
	for i := 0; i < b.N; i++ {
		prometheus(b, series)
	}
}

type fixture struct {
	points     []sample
	wantValues int // TsFile may terminate before all values are read.
}

func intact(points []sample) fixture { return fixture{points, len(points)} }

type encoded struct {
	prom, times, values []byte
}

func experiment(t *testing.T, chunks ...fixture) []encoded {
	t.Helper()
	result := make([]encoded, len(chunks))
	var input strings.Builder
	for i, want := range chunks {
		data, decoded := prometheus(t, want.points)
		result[i].prom = data
		for _, s := range decoded {
			fmt.Fprintf(&input, "%d %016x ", s.ms, s.bits)
		}
		input.WriteByte('\n')
	}
	cmd := exec.Command("java", "TsFileProbe.java")
	cmd.Stdin = strings.NewReader(input.String())
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("TsFile: %v\n%s", err, stderr.String())
	}
	lines := strings.Split(strings.TrimSuffix(string(out), "\n"), "\n")
	if len(lines) != 3*len(chunks) {
		t.Fatalf("unexpected TsFile output: %q", out)
	}
	for i, want := range chunks {
		fields := strings.Fields(lines[3*i])
		if len(fields) != 2 {
			t.Fatalf("chunk %d: missing TsFile stream", i)
		}
		result[i].times, err = hex.DecodeString(fields[0])
		if err != nil {
			t.Fatal(err)
		}
		result[i].values, err = hex.DecodeString(fields[1])
		if err != nil {
			t.Fatal(err)
		}
		ms, values := strings.Fields(lines[3*i+1]), strings.Fields(lines[3*i+2])
		if len(ms) != len(want.points) || len(values) != want.wantValues {
			t.Fatalf("chunk %d: got %d times / %d values, want %d / %d",
				i, len(ms), len(values), len(want.points), want.wantValues)
		}
		for j, s := range want.points {
			if ms[j] != fmt.Sprint(s.ms) {
				t.Fatalf("chunk %d, row %d: got timestamp %s, want %d", i, j, ms[j], s.ms)
			}
			if j < want.wantValues && values[j] != fmt.Sprintf("%016x", s.bits) {
				t.Fatalf("chunk %d, row %d: got bits %s, want %016x", i, j, values[j], s.bits)
			}
		}
		t.Logf("chunk %d: Prometheus %d B, TsFile time %d B, values %d B, decoded %d times / %d values",
			i, len(result[i].prom), len(result[i].times), len(result[i].values), len(ms), len(values))
	}
	return result
}

func TestChunks(t *testing.T) {
	// 129 samples fill a 128-delta block. The last sample starts another block.
	var regular []sample
	for i := int64(0); i < 130; i++ {
		regular = append(regular, sample{1700000000000 + i*1000, series[0].bits})
	}
	got := experiment(t, intact(series), intact(series[:4]), intact(series[4:5]), intact(series[5:]),
		intact(regular), intact(series))
	if !bytes.Equal(got[0].times, got[5].times) || !bytes.Equal(got[0].values, got[5].values) ||
		!bytes.Equal(got[0].prom, got[5].prom) {
		t.Fatal("state crossed chunk boundary")
	}
	if len(got[4].times) != 2*24 {
		t.Fatal("expected two TS_2DIFF headers with zero-width residuals")
	}
}

func TestTerminatorCollision(t *testing.T) {
	const end = 0x7ff8000000000000
	// A literal first word is read unconditionally. Subsequent words use a sentinel.
	experiment(t,
		fixture{[]sample{{10, 0}, {12, end}, {15, 1}}, 1},
		intact([]sample{{10, end}, {12, 0}, {15, 1}}),
		fixture{[]sample{{10, end}, {12, end}, {15, 1}}, 1},
		fixture{[]sample{{10, 0}, {12, end}, {15, end}, {18, 1}}, 1},
	)
}

func TestWire(t *testing.T) {
	chunk := experiment(t, intact(series[:4]))[0]
	// TS_2DIFF: count=3, width=1, min delta=2, first timestamp=10, residuals=011.
	if fmt.Sprintf("%x", chunk.times) != "00000003000000010000000000000002000000000000000a60" {
		t.Fatalf("unexpected TS_2DIFF bytes %x", chunk.times)
	}
	// Exclude the TsFile terminator and padding after the four values.
	if len(chunk.values) < 8 || fmt.Sprintf("%x", chunk.values[:8]) != "3ff0000000000000" ||
		!strings.HasPrefix(bits(chunk.values[8:]), "11"+"111111"+"000000"+"1"+"10"+"1"+"0") {
		t.Fatalf("unexpected TsFile XOR bytes %x", chunk.values)
	}
	// Count, signed varint(10), first value and uvarint(2).
	if len(chunk.prom) < 12 || fmt.Sprintf("%x", chunk.prom[:12]) != "0004143ff000000000000002" {
		t.Fatalf("unexpected Prometheus header %x", chunk.prom)
	}
	// XOR 1, delta-of-delta +1, reused XOR window, unchanged delta and value.
	mask := strings.Repeat("0", 32) + "1"
	want := "11" + "11111" + "100001" + mask + "10" + "00000000000001" + "10" + mask + "0" + "0"
	if !strings.HasPrefix(bits(chunk.prom[12:]), want) {
		t.Fatalf("unexpected Prometheus XOR bytes %x", chunk.prom)
	}
}

func bits(data []byte) string {
	var b strings.Builder
	for _, x := range data {
		fmt.Fprintf(&b, "%08b", x)
	}
	return b.String()
}
