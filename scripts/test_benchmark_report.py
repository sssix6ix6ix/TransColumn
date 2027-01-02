"""Exercise the report builder without compiling Rust or timing CI runners."""
import json
from pathlib import Path
import tempfile
import unittest

import benchmark_report as report


class BenchmarkReport(unittest.TestCase):
    def setUp(self):
        samples = [dict(seconds=0.1, conversion_seconds=0.02), dict(seconds=0.3, conversion_seconds=0.04)]
        self.first = dict(tool="transcolumn", rows=100, samples=samples, dictionary=False)
        self.second = dict(self.first, tool="pyarrow")

    def compare(self, *records):
        return report.comparison("convert", "V1", records, 2, ["transcolumn", "pyarrow"], dictionary=False)

    def test_separate_medians_and_input_identity(self):
        case = self.compare(self.second, dict(self.first, dictionary=True), self.first)
        self.assertEqual(list(case["tools"]), ["transcolumn", "pyarrow"])
        self.assertEqual(case["input"], dict(rows=100, dictionary=False))
        metrics = case["tools"]["transcolumn"]
        self.assertEqual(metrics["median"], dict(seconds=0.2, conversion_seconds=0.03))
        self.assertEqual(metrics["samples"], self.first["samples"])
        summary = report.summary(dict(cases=[case], info=dict(runs=2)))
        self.assertIn("Преобразование | `transcolumn` 30.000", summary)

    def test_missing_duplicate_or_incomparable_paths_fail(self):
        for extra in [[], [self.second, self.second], [dict(self.second, rows=101)],
                      [dict(self.second, samples=[dict(conversion_seconds=0.2)] * 2)],
                      [dict(self.second, samples=[dict(seconds=0.1)])]]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.compare(self.first, *extra)

    def test_linux_examples_use_ms_and_kib(self):
        stats = 'wall_ms=1.500 cpu_ms=1.200 peak=2048 kB'
        fsst = report.codec_sample('shared Concatenated codes=123 output=450 ' + stats)
        self.assertEqual(fsst, dict(conversion_seconds=0.0015, cpu_seconds=0.0012,
                                    peak_rss_bytes=2097152, output_bytes=450))
        alp = report.codec_sample('integers direct bytes=321 patches=511 ' + stats)
        self.assertEqual(alp["patches"], 511)
        self.assertNotIn("output_bytes", alp)

    def test_history_keeps_only_comparable_recent_medians(self):
        info = dict(cpu='A', profile='standard', runs=2, dirty=False, timestamp='now', packages={'pyarrow': '1'})
        case = self.compare(self.first, self.second)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'results.json'
            for commit in range(32):
                result = dict(info=dict(info, commit=str(commit)), cases=[case])
                report.add_history(result, path)
                path.write_text(json.dumps(result))
            self.assertEqual([r['commit'] for r in result['history']], list(map(str, range(2, 32))))
            self.assertEqual(result['history'][-1]['medians'][0]['pyarrow'], case['tools']['pyarrow']['median'])
            for change in [dict(cpu='B'), dict(runs=1), dict(packages={'pyarrow': '2'}), dict(profile='smoke')]:
                with self.subTest(change=change):
                    result = dict(info=dict(info, commit='new', **change), cases=[case])
                    report.add_history(result, path)
                    self.assertEqual(len(result['history']), 1)
            for change in [dict(input=dict(rows=100, dictionary=True)), dict(tools={'pyarrow': case['tools']['pyarrow']})]:
                result = dict(info=dict(info, commit='new'), cases=[dict(case, **change)])
                report.add_history(result, path)
                self.assertEqual(len(result['history']), 1)

    def test_standalone_html_matches_json_and_survives_invalid_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            data = dict(info=dict(system="</script>"), cases=[self.compare(self.first, self.second)])
            report.publish(data, output)
            with self.assertRaises(ValueError):
                report.publish(dict(value=float("nan")), output)
            html = (output / "index.html").read_text(encoding="utf-8")
            embedded = html.split('<script type="application/json" id="data">')[1].split('</script>')[0]
            self.assertEqual(json.loads(embedded), data)
            self.assertEqual(json.loads((output / "results.json").read_text(encoding="utf-8")), data)


if __name__ == "__main__":
    unittest.main()
