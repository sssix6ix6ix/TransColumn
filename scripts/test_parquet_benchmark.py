"""Run after building the release CLI and the parquet_rewrite example."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import unittest


def reports(*args):
    script = Path(__file__).with_name("parquet-check.py")
    output = subprocess.check_output([sys.executable, script, *args], text=True)
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


class BenchmarkReports(unittest.TestCase):
    def check_sample(self, report):
        self.assertEqual(report["samples"], [report["median"]])
        sample = report["median"]
        self.assertGreater(sample["seconds"], 0)
        self.assertGreaterEqual(sample["cpu_seconds"], 0)
        self.assertGreater(sample["peak_rss_bytes"], 0)
        self.assertGreater(sample["output_bytes"], 0)
        return sample

    def test_conversion_timers(self):
        # The last row must form a second, partial group in all three paths.
        results = reports("--runs", "1", "--rows", "122881")
        tools = ["transcolumn", "pyarrow", "pyarrow_stream"]
        self.assertCountEqual(
            [(r["tool"], r["data_page_version"], r["dictionary"]) for r in results],
            itertools.product(tools, ["1.0", "2.0"], [False, True]),
        )
        for result in results:
            sample = self.check_sample(result)
            self.assertGreater(sample["conversion_seconds"], 0)
            self.assertLessEqual(sample["conversion_seconds"], sample["seconds"])

    def test_whole_groups_use_process_timers(self):
        results = reports("--group-runs", "1")
        tools = ["merge", "compact", "duckdb", "parquet-rs"]
        self.assertCountEqual(
            [(r["tool"], r["group_rows"]) for r in results],
            itertools.product(tools, [8192, 131072]),
        )
        for result in results:
            self.assertNotIn("conversion_seconds", self.check_sample(result))


if __name__ == "__main__":
    unittest.main()
