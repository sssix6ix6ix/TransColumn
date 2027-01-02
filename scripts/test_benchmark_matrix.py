"""Correctness checks for comparisons; no elapsed-time assertions or Rust builds."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import benchmark_matrix as matrix


class Matrix(unittest.TestCase):
    def test_worker_timer_is_separate_from_logs_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'result'
            output.write_bytes(b'123')
            code = "print('x' * 100000); print('seconds 0.125', end='')"
            command = [sys.executable, '-S', '-c', code]
            sample = matrix.measure(command, output, conversion_timer=True)
            self.assertEqual(sample['conversion_seconds'], 0.125)
            self.assertEqual(sample['output_bytes'], 3)
            self.assertGreater(sample['seconds'], 0)
            self.assertGreater(sample['peak_rss_bytes'], 0)
            with self.assertRaises(subprocess.CalledProcessError):
                matrix.measure([*command[:-1], 'raise SystemExit(1)'], output)

    def test_rotation_excludes_warmup_and_verifies_every_output(self):
        calls = []
        verified = []

        def run(tool, output, conversion_timer):
            self.assertTrue(conversion_timer)
            self.assertFalse(output.exists())
            calls.append(tool)
            output.write_text(tool)
            return len(calls)

        with tempfile.TemporaryDirectory() as tmp, patch.object(matrix, 'measure', run):
            samples = matrix.sample_paths(dict(a='a', b='b', c='c'), 2, Path(tmp) / 'out',
                                          lambda path, tool: verified.append(path.read_text()))
        self.assertEqual(calls, list('abcbcacab'))
        self.assertEqual(verified, calls)
        self.assertEqual(samples, dict(a=[6, 8], b=[4, 9], c=[5, 7]))

    def test_stream_checks_values_types_order_length_and_physical_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / 'source.parquet', Path(tmp) / 'output.parquet'
            data = pa.table({'a': [2, None, 1, 3]})
            pq.write_table(data, src, row_group_size=2, compression='snappy')
            pq.write_table(data, dst, row_group_size=3, compression='zstd')
            matrix.verify_stream(src, dst, 'pyarrow_stream', 'zstd')
            with self.assertRaisesRegex(ValueError, 'partition'):
                matrix.verify_stream(src, dst, 'transcolumn', 'zstd')
            with self.assertRaisesRegex(ValueError, 'SNAPPY'):
                matrix.verify_stream(src, dst, 'pyarrow_stream', 'snappy')
            for case in [data.slice(0, 3), data.take([3, 1, 2, 0]), pa.table({'a': [2, 0, 1, 3]}),
                         data.cast(pa.schema([('a', pa.int32())])), data.replace_schema_metadata({'unit': 'ms'})]:
                pq.write_table(case, dst, row_group_size=2, compression='zstd')
                with self.assertRaises(ValueError):
                    matrix.verify_stream(src, dst, 'pyarrow_stream', 'zstd')

    def test_external_input_is_pinned_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'invalid.parquet'
            path.write_bytes(b'changed dataset')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                matrix.streaming(Path(tmp), 1, path, 'test', 'bad')
