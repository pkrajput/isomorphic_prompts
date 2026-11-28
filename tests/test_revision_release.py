"""Cheap synthetic checks; never execute saved model programs or call APIs."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'opcode_analysis'))
from prepare_gemma_partial_followup import mix_mbpp, mix_pairs, transform
from run_gemma_followup import extract


class RevisionReleaseTests(unittest.TestCase):
    def test_one_sided_contracts_and_wrong_side(self):
        original = ['assert solve(3) == 4']
        full = ['assert solve(-88) == -86']
        encoded = mix_mbpp(original, full, 'Enc-only')
        decoded = mix_mbpp(original, full, 'Dec-only')
        self.assertEqual(encoded, ['assert solve(3) == -86'])
        self.assertEqual(decoded, ['assert solve(-88) == 4'])
        exec(encoded[0], {'solve': lambda x: 2 * (x + 1) - 94})
        exec(decoded[0], {'solve': lambda x: (x + 94) // 2 + 1})
        with self.assertRaises(AssertionError):
            exec(decoded[0], {'solve': lambda x: 2 * (x + 1) - 94})
        with self.assertRaises(AssertionError):
            mix_mbpp(original, ['assert solve(-88) == -84'], 'Enc-only')

    def test_io_sides_preserve_non_io_fields(self):
        old = [{'input': '3\n', 'output': '4\n', 'tag': 'keep'}]
        full = [{'input': '-88\n', 'output': '-86\n', 'tag': 'keep'}]
        self.assertEqual(mix_pairs(old, full, 'Enc-only')[0], {'input':'3\n','output':'-86\n','tag':'keep'})
        self.assertEqual(mix_pairs(old, full, 'Dec-only')[0], {'input':'-88\n','output':'4\n','tag':'keep'})
        self.assertEqual(transform(transform('-3, 0, 42'), inverse=True), '-3, 0, 42')

    def test_static_recurses_into_nested_function(self):
        from extract_opcodes import extract_opcodes
        counts, status = extract_opcodes('def f(x):\n    def nested(y):\n        return y + 1\n    return nested(x)\n', 1)
        self.assertEqual(status, 'ok')
        self.assertGreater(counts.get('BINARY_OP', 0), 0)

    def test_saved_extraction_priority(self):
        self.assertEqual(extract('```\nwrong\n```\n```python\nright\n```'), 'right')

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
