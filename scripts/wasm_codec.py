"""Local WASM codec experiment. No filesystem or host imports for the guest."""
from contextlib import contextmanager
from statistics import median
from threading import Event, Thread
from time import monotonic
from timeit import repeat

import wasmtime as wasm


BLOCK_LIMIT = 65536
TICK_SECONDS = 0.01
TIMEOUT_TICKS = 10
XOR_TABLE = bytes(x ^ 0xA5 for x in range(256))

# In-place XOR over [0, length). Encoding and decoding are identical.
CODEC = """
(module
  (memory (export "memory") 1)
  (func (export "transform") (param $length i32) (result i32)
    (local $i i32)
    (block $done
      (loop $next
        (br_if $done (i32.eq (local.get $i) (local.get $length)))
        (i32.store8 (local.get $i)
          (i32.xor (i32.load8_u (local.get $i)) (i32.const 0xa5)))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $next)))
    (local.get $length)))
"""


@contextmanager
def timed_engine():
    config = wasm.Config()
    config.consume_fuel = True
    config.epoch_interruption = True
    with wasm.Engine(config) as engine:
        stop = Event()

        def tick():
            while not stop.wait(TICK_SECONDS):
                engine.increment_epoch()

        clock = Thread(target=tick)
        clock.start()
        try:
            yield engine
        finally:
            stop.set()
            clock.join()


def run(engine, module, source: bytearray, *, fuel=2_000_000) -> bytearray:
    length = len(source)
    if length > BLOCK_LIMIT:
        raise ValueError("block too large")
    # Drop even a partially modified memory on any error.
    with wasm.Store(engine) as store:
        store.set_limits(memory_size=BLOCK_LIMIT, memories=1, tables=0)
        store.set_fuel(fuel)
        # The first tick can arrive immediately. Check wall time on return too.
        store.set_epoch_deadline(TIMEOUT_TICKS + 1)
        deadline = monotonic() + TIMEOUT_TICKS * TICK_SECONDS
        exports = wasm.Instance(store, module, []).exports(store)
        memory = exports["memory"]
        memory.write(store, source)
        written = exports["transform"](store, length)
        if monotonic() > deadline:
            raise TimeoutError("codec deadline exceeded")
        if written != length:
            raise ValueError(f"returned length {written} instead of {length}")
        return memory.read(store, 0, written)


def measure(operation, expected, calls):
    # Warm up and compare with the reference outside the timed loop.
    if operation() != expected:
        raise AssertionError("unexpected output")
    times = repeat(operation, repeat=7, number=calls)
    return median(times) * 1e6 / calls


def benchmark():
    print("bytes  native_us  write_read_us  wasm_us  wasm/native")
    with timed_engine() as engine, wasm.Store(engine) as store:
        module = wasm.Module(engine, CODEC)
        memory = wasm.Memory(store, wasm.MemoryType(wasm.Limits(1, 1)))
        for size in (1024, BLOCK_LIMIT):
            source = bytearray(range(256)) * (size // 256)
            expected = bytes(x ^ 0xA5 for x in source)

            def copies():
                memory.write(store, source)
                return memory.read(store, 0, size)

            native = measure(lambda: source.translate(XOR_TABLE), expected, 5000)
            copying = measure(copies, source, 5000)
            total = measure(lambda: run(engine, module, source), expected, 500)
            print(f"{size:5} {native:10.2f} {copying:14.2f} {total:8.2f} {total / native:12.2f}")


if __name__ == "__main__":
    benchmark()
