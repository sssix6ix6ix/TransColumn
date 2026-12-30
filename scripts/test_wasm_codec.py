"""Check a fixed-size codec and failures after the guest has started writing."""
import unittest
from unittest.mock import patch

import wasmtime as wasm

from wasm_codec import BLOCK_LIMIT, CODEC, run, timed_engine


class CodecCheck(unittest.TestCase):
    def setUp(self):
        self.engine = self.enterContext(timed_engine())

    def test_round_trip(self):
        module = wasm.Module(self.engine, CODEC)
        for length in (0, 1, 257, BLOCK_LIMIT):
            with self.subTest(length=length):
                original = bytes(i % 256 for i in range(length))
                source = bytearray(original)
                encoded = run(self.engine, module, source)
                self.assertEqual(source, original)
                self.assertEqual(encoded, bytes(x ^ 0xA5 for x in original))
                self.assertEqual(run(self.engine, module, encoded), original)

    def test_oversized_input(self):
        module = wasm.Module(self.engine, CODEC)
        with self.assertRaisesRegex(ValueError, "block too large"):
            run(self.engine, module, bytearray(BLOCK_LIMIT + 1))

    def failure(self, body, **options):
        # Every fault follows a write to the first byte of the guest's buffer.
        module = wasm.Module(self.engine, f"""
            (module
              (memory (export "memory") 1)
              (func (export "transform") (param i32) (result i32)
                (i32.store8 (i32.const 0) (i32.const 42))
                {body}))
        """)
        source = bytearray(b"original")
        try:
            with patch.object(wasm.Memory, "read", side_effect=AssertionError("partial read")):
                run(self.engine, module, source, **options)
        finally:
            self.assertEqual(source, b"original")

    def test_module_trap(self):
        with self.assertRaises(wasm.Trap) as error:
            self.failure("unreachable")
        self.assertEqual(error.exception.trap_code, wasm.TrapCode.UNREACHABLE)

    def test_short_result(self):
        with self.assertRaisesRegex(ValueError, "length 1 "):
            self.failure("(i32.const 1)")

    def test_memory_budget(self):
        # Without the host cap, memory.grow would return the previous size (1).
        with self.assertRaisesRegex(ValueError, "length -1 "):
            self.failure("(memory.grow (i32.const 1))")

    def test_fuel_budget(self):
        with self.assertRaisesRegex(wasm.Trap, "fuel"):
            self.failure("(loop (br 0)) unreachable")

    def test_late_return_before_next_tick(self):
        with patch("wasm_codec.monotonic", side_effect=[0.0, 0.101]):
            with self.assertRaises(TimeoutError):
                self.failure("(local.get 0)")

    def test_time_budget(self):
        # Give the guest enough fuel for the timer to interrupt it first.
        with self.assertRaises(wasm.Trap) as error:
            self.failure("(loop (br 0)) unreachable", fuel=10_000_000_000)
        self.assertEqual(error.exception.trap_code, wasm.TrapCode.INTERRUPT)


if __name__ == "__main__":
    unittest.main()
