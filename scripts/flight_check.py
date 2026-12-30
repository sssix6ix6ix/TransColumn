"""Check Arrow Flight DoExchange with at most one unacknowledged batch."""
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import pyarrow as pa
import pyarrow.flight as flight


REFERENCE = Path(__file__).resolve().parents[1] / "crates/transcolumn/tests/fixtures/nested.arrow"
HOST = "127.0.0.1"
TIMEOUT = 10


class Source(flight.FlightServerBase):
    def __init__(self):
        self.reads = 0
        self.waiting = Event()
        self.second_read = Event()
        self.cancelled = Event()
        super().__init__((HOST, 0))

    def do_exchange(self, context, descriptor, reader, writer):
        with pa.ipc.open_file(REFERENCE) as source:
            count = 0 if descriptor.command == b"empty" else source.num_record_batches
            writer.write_metadata(str(count).encode())
            writer.begin(source.schema)
            for i in range(count):
                if i == 1 and descriptor.command == b"short":
                    return  # A clean RPC end alone cannot prove completeness.
                if i == 1 and descriptor.command == b"abort":
                    raise flight.FlightInternalError("source interrupted")
                self.reads += 1
                if i == 1:
                    self.second_read.set()
                batch = source.get_batch(i)
                if i == 1 and descriptor.command == b"change":
                    batch = batch.drop_columns(["items"])
                if not batch.schema.equals(source.schema, check_metadata=True):
                    raise pa.ArrowInvalid("schema changed during exchange")
                writer.write_batch(batch)
                del batch
                self.waiting.set()
                try:
                    ack = reader.read_chunk()
                except (StopIteration, flight.FlightCancelledError):
                    if context.is_cancelled():
                        self.cancelled.set()
                        return
                    raise pa.ArrowInvalid("missing acknowledgement")
                if ack.data is not None or ack.app_metadata != str(i + 1).encode():
                    raise pa.ArrowInvalid("bad acknowledgement")


def receive(client, output, command=b"copy", after_write=None):
    descriptor = flight.FlightDescriptor.for_command(command)
    options = flight.FlightCallOptions(timeout=TIMEOUT)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "received.arrow"
        replies, stream = client.do_exchange(descriptor, options)
        try:
            expected = int(stream.read_chunk().app_metadata.to_pybytes())
            written = 0
            with pa.ipc.new_file(staged, stream.schema) as sink:
                for chunk in stream:
                    sink.write_batch(chunk.data)
                    del chunk
                    written += 1
                    if after_write:
                        after_write(sink, written)
                    replies.write_metadata(str(written).encode())
            if written != expected:
                raise ValueError(f"expected {expected} batches, received {written}")
        except BaseException:
            stream.cancel()
            # Closing can report cancellation or repeat the server's original error.
            with suppress(flight.FlightError, pa.ArrowInvalid):
                replies.close()
            raise
        replies.close()
        output.hardlink_to(staged)


class FlightCheck(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "result.arrow"
        self.server = self.enterContext(Source())
        self.client = self.enterContext(flight.FlightClient((HOST, self.server.port)))

    def test_slow_receiver(self):
        def pause(sink, written):
            self.assertFalse(self.output.exists())
            if written == 1:
                self.assertTrue(self.server.waiting.wait(TIMEOUT))
                self.assertFalse(self.server.second_read.wait(0.1))
            self.assertEqual(self.server.reads, written)

        receive(self.client, self.output, after_write=pause)
        self.assertEqual(list(self.root.iterdir()), [self.output])
        with pa.ipc.open_file(REFERENCE) as source, pa.ipc.open_file(self.output) as result:
            self.assertTrue(result.schema.equals(source.schema, check_metadata=True))
            self.assertEqual(result.num_record_batches, source.num_record_batches)
            self.assertEqual(self.server.reads, 2)
            for i in range(source.num_record_batches):
                batch = result.get_batch(i)
                batch.validate(full=True)
                self.assertTrue(batch.equals(source.get_batch(i), check_metadata=True), i)

    def test_empty(self):
        receive(self.client, self.output, b"empty")
        with pa.ipc.open_file(REFERENCE) as source, pa.ipc.open_file(self.output) as result:
            self.assertTrue(result.schema.equals(source.schema, check_metadata=True))
            self.assertEqual(result.num_record_batches, 0)

    def test_schema_change(self):
        with self.assertRaisesRegex(pa.ArrowInvalid, "schema changed"):
            receive(self.client, self.output, b"change")
        self.assertEqual(self.server.reads, 2)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_early_eof(self):
        with self.assertRaisesRegex(ValueError, "expected 2 batches, received 1"):
            receive(self.client, self.output, b"short")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_rpc_error(self):
        with self.assertRaisesRegex(flight.FlightInternalError, "source interrupted"):
            receive(self.client, self.output, b"abort")
        self.assertEqual(self.server.reads, 1)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cancellation(self):
        def cancel(sink, written):
            raise InterruptedError("cancelled by receiver")

        with self.assertRaisesRegex(InterruptedError, "cancelled by receiver"):
            receive(self.client, self.output, after_write=cancel)
        self.assertTrue(self.server.cancelled.wait(TIMEOUT))
        self.assertEqual(self.server.reads, 1)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_receiver_failure(self):
        def close_early(sink, written):
            sink.close()  # The next IPC write must fail before its acknowledgement.

        with self.assertRaisesRegex(pa.ArrowInvalid, "Destination already closed"):
            receive(self.client, self.output, after_write=close_early)
        self.assertTrue(self.server.cancelled.wait(TIMEOUT))
        self.assertEqual(self.server.reads, 2)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_occupied_path(self):
        self.output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            receive(self.client, self.output)
        self.assertEqual(list(self.root.iterdir()), [self.output])
        self.assertEqual(self.output.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
