"""Cheap synthetic checks; never execute saved model programs or call APIs."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'opcode_analysis'))


class RevisionReleaseTests(unittest.TestCase):
    def test_static_recurses_into_nested_function(self):
        from extract_opcodes import extract_opcodes
        counts, status = extract_opcodes('def f(x):\n    def nested(y):\n        return y + 1\n    return nested(x)\n', 1)
        self.assertEqual(status, 'ok')
        self.assertGreater(counts.get('BINARY_OP', 0), 0)

    @unittest.skipUnless(sys.version_info[:3] == (3,14,10) and importlib.util.find_spec('dynamic_native'), 'requires built CPython 3.14.10 native counter')
    def test_runtime_counts_increase_with_executed_loop(self):
        from dynamic_native_collector import NativeCollector
        def count(n):
            unit = compile('def f(n):\n    total=0\n    for i in range(n):\n        total += i\n    return total\nf(n)\n', '<synthetic>', 'exec')
            collector = NativeCollector(unit)
            collector.reset();collector.start()
            try:exec(unit, {'n':n})
            finally:collector.stop()
            result=collector.result()
            self.assertEqual(result['instruction_count'], sum(result['opcodes'].values()))
            return result['instruction_count']
        self.assertGreater(count(20), count(2))


if __name__ == '__main__':
    unittest.main()
