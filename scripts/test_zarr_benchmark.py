"""Exercise the release example and both Zarr writers on Linux."""
import json
from pathlib import Path
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).with_name("zarr-check.py")


class ZarrBenchmark(unittest.TestCase):
    def test_dense_grids_and_control(self):
        output = subprocess.check_output([sys.executable, SCRIPT, "--runs", "1"], text=True)
        reports = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(len(reports), 8)
        cases = {(r["grid"], r["shard"], r["method"]): r for r in reports}
        for grid in (8, 32):
            for shard in (1, 4):
                for method in ("direct", "full"):
                    report = cases[grid, shard, method]
                    sample = report["median"]
                    self.assertEqual(report["samples"], [sample])
                    self.assertGreater(sample["seconds"], 0)
                    self.assertGreater(sample["cpu_seconds"], 0)
                    self.assertGreater(sample["peak_rss_bytes"], 0)
                    self.assertEqual(sample["input_objects"], grid**2)
                    self.assertEqual(sample["output_objects"], (grid // shard)**2)
                    self.assertEqual(sample["copied_chunks"], grid**2 if method == "direct" else 0)
                    self.assertEqual(sample["decoded_chunks"], grid**2 if method == "full" else 0)
                    # Every slot keeps its 16-byte entry. Each shard has one CRC32C.
                    self.assertGreater(sample["read_bytes"], grid**2 * 20)
                    self.assertEqual(sample["read_bytes"] - sample["written_bytes"],
                                     4 * (grid**2 - (grid // shard)**2))
                    self.assertEqual(sample["read_bytes"], cases[grid, 1, "direct"]["median"]["read_bytes"])

    def test_reject_invalid_repetitions(self):
        result = subprocess.run([sys.executable, SCRIPT, "--runs", "0"], capture_output=True)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
