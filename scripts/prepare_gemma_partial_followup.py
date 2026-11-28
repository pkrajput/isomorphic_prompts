"""Freeze one-sided contracts on the existing Gemma paired 50-task cohorts."""
from collections import Counter
from pathlib import Path
import ast
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'evidence/gemma_architecture_followup'
OUT = ROOT / 'evidence/gemma_partial_contract_followup'
FULL = """### Encoding Contract (must follow exactly)
All integers in the input have been encoded using the formula: x' = 2*x - 94
To decode an input integer: x = (x' + 94) / 2
Your output integers must also be encoded the same way.

Examples:
- An input value that appears as -74 represents the original value 10
- If your computed answer is 10, you must output -74
- If your computed answer is 0, you must output -94"""
CONTRACTS = {
    'Enc-only': """### Encoding Contract (must follow exactly)
Your inputs are in their original (unencoded) form --- read them as-is.
Your output integers must be encoded using the formula: x' = 2*x - 94

Examples:
- If your computed answer is 10, you must output -74
- If your computed answer is 0, you must output -94""",
    'Dec-only': """### Encoding Contract (must follow exactly)
All integers in the input have been encoded using the formula: x' = 2*x - 94
To decode an input integer: x = (x' + 94) / 2
Your outputs must remain in their original (unencoded) form.

Examples:
- An input value that appears as -74 represents the original value 10
- If your computed answer is 10, you must output 10
- If your computed answer is 0, you must output 0""",
}
PATTERN = re.compile(r'(?<![.\d])(-?\d+)(?![.\d])')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform(text, inverse=False):
    def replace(match):
        try:
            n = int(match[0])
        except ValueError:
            # Match the released transform's handling of numeric strings
            # beyond Python's integer conversion limit.
            return match[0]
        if inverse:
            assert (n + 94) % 2 == 0
            return str((n + 94) // 2)
        try:
            return str(2 * n - 94)
        except ValueError:
            return match[0]
    return PATTERN.sub(replace, text)


def sides(test):
    nodes = ast.parse(test).body
    assert len(nodes) == 1 and isinstance(nodes[0], ast.Assert)
    expr = nodes[0].test
    assert isinstance(expr, ast.Compare) and len(expr.ops) == 1
    assert isinstance(expr.ops[0], ast.Eq) and nodes[0].msg is None
    return ast.get_source_segment(test, expr.left), ast.get_source_segment(test, expr.comparators[0])


def mix_mbpp(original, full, condition):
    result = []
    assert len(original) == len(full)
    for old, new in zip(original, full):
        left, right = sides(old)
        ileft, iright = sides(new)
        match = re.fullmatch(r'(\w+)\s*\((.*)\)', left)
        assert match, left
        name, args = match.groups()
        assert ileft == f'{name}({transform(args)})'
        assert iright == transform(right)
        assert transform(transform(args), inverse=True) == args
        assert transform(iright, inverse=True) == right
        result.append(f'assert {left if condition == "Enc-only" else ileft} == '
                      f'{iright if condition == "Enc-only" else right}')
    return result


def mix_pairs(original, full, condition):
    assert len(original) == len(full)
    result = []
    for old, new in zip(original, full):
        assert set(old) == set(new)
        for side in ('input', 'output'):
            assert transform(old[side]) == new[side]
            assert transform(new[side], inverse=True) == old[side]
        assert all(old[k] == new[k] for k in old if k not in ('input', 'output'))
        row = dict(old)
        side = 'output' if condition == 'Enc-only' else 'input'
        row[side] = new[side]
        result.append(row)
    return result


def make_record(original, full, condition):
    ds = original['dataset']
    assert original['problem_id'] == full['problem_id']
    oracle = dict(original['oracle'])
    prompt = full['prompt']
    assert prompt.count(FULL) == 1
    prompt = prompt.replace(FULL, CONTRACTS[condition])
    if ds == 'mbpp':
        tests = mix_mbpp(original['oracle']['test_list'], full['oracle']['test_list'], condition)
        oracle['test_list'] = tests
        # The archived Full-ISO generator displays the original example.
        # Preserve it in both partial conditions to avoid an asymmetric repair.
        old_example = original['oracle']['test_list'][0]
        marker = f'Example test:\n```python\n{old_example}\n```'
        assert prompt.count(marker) == 1
        count = len(tests)
    elif ds == 'effibench':
        tests = mix_pairs(json.loads(original['oracle']['generated_tests']),
                          json.loads(full['oracle']['generated_tests']), condition)
        oracle['generated_tests'] = json.dumps(tests)
        count = len(tests)
    else:
        assert set(full['oracle']) == {'public_tests', 'private_tests'}
        # Use exactly the public/private suite present in Full ISO. Original
        # additionally contains generated tests, absent from the archived ISO.
        oracle = {key: mix_pairs(original['oracle'][key], full['oracle'][key], condition)
                  for key in full['oracle']}
        count = sum(len(v) for v in oracle.values())
    record = {k: original[k] for k in ['dataset', 'row_index', 'problem_id']}
    record.update(condition=condition, prompt=prompt,
                  prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), oracle=oracle,
                  source_original_prompt_sha256=original['prompt_sha256'],
                  source_iso_prompt_sha256=full['prompt_sha256'],
                  contract=CONTRACTS[condition], iso_params={'a': 2, 'b': -94})
    return record, count


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'design.json').exists():
        design = json.loads((OUT / 'design.json').read_text())
        assert sha(OUT / 'prompts_and_oracles.jsonl') == design['payload_sha256']
        print('Existing frozen partial-contract design retained.')
        return
    design = json.loads((BASE / 'design.json').read_text())
    assert sha(BASE / 'prompts_and_oracles.jsonl') == design['payload_sha256']
    saved = {}
    for line in (BASE / 'prompts_and_oracles.jsonl').open():
        row = json.loads(line)
        if row['condition'] in ('Original', 'ISO'):
            assert hashlib.sha256(row['prompt'].encode()).hexdigest() == row['prompt_sha256']
            saved[(row['dataset'], row['condition'], row['row_index'])] = row
    counts = Counter()
    with (OUT / 'prompts_and_oracles.jsonl').open('w') as stream:
        for ds, tasks in design['selected_tasks'].items():
            assert len(tasks) == len({r['problem_id'] for r in tasks}) == 50
            for task in tasks:
                original = saved[(ds, 'Original', task['row_index'])]
                full = saved[(ds, 'ISO', task['row_index'])]
                assert original['problem_id'] == task['problem_id']
                for condition in CONTRACTS:
                    record, ntests = make_record(original, full, condition)
                    stream.write(json.dumps(record) + '\n')
                    counts[ds + ' / ' + condition + ' / tasks'] += 1
                    counts[ds + ' / ' + condition + ' / tests'] += ntests
    new = {k: design[k] for k in ['models', 'tasks_per_dataset', 'selected_tasks', 'temperature',
           'max_output_tokens', 'thinking_level', 'completions_per_task_condition_model', 'extraction']}
    new.update(state='prepared', conditions=list(CONTRACTS), planned_completions=3000,
               selection='Reuse every task from the frozen Gemma 50-task/dataset design; no new sampling or performance-based exclusions.',
               prompt_policy='Reuse Full-ISO prompts, replacing only the contract. Enc-only contract follows the archived output-only wording. Dec-only is corrected input-only, without oracle-help examples. Original worked examples, including the MBPP displayed assert, remain in their original form as in the prior Full-ISO run; no asymmetric example repair.',
               condition_definitions={'Enc-only': 'Original inputs; affine-encoded expected outputs: E_Y(f(x)).',
                                      'Dec-only': 'Affine-encoded inputs; original expected outputs: f(E_X^-1(x)).'},
               mapping={'a': 2, 'b': -94}, baseline_design=str(BASE / 'design.json'),
               baseline_design_sha256=sha(BASE / 'design.json'),
               baseline_payload_sha256=design['payload_sha256'],
               baseline_outcomes_sha256=sha(BASE / 'test_outcomes.jsonl'),
               payload_sha256=sha(OUT / 'prompts_and_oracles.jsonl'),
               baseline_reuse='Reuse previously saved Original/Full-ISO outcomes. Do not rerun baseline or synonyms.',
               test_scope='BigOBench partial conditions use the same public/private tests as saved Full ISO. Saved Original also evaluates generated tests; report this inherited suite difference when comparing to Original. Enc-only versus Dec-only uses identical test identities.',
               runs_are_separate_followup=True)
    (OUT / 'design.json').write_text(json.dumps(new, indent=2) + '\n')
    audit = {'passed': True, 'counts': dict(counts), 'unique_task_conditions': 300,
             'checks': ['Exact same 150 tasks and affine mapping as original Gemma follow-up',
                        'Full saved I/O transforms independently reproduced and exactly inverted',
                        'One side copied from Original and the other from Full ISO',
                        'Original worked examples preserved exactly as in the saved Full-ISO prompts',
                        'Boolean and nonnumeric values preserved by the original serialized transform'],
             'contracts': CONTRACTS, 'preparer_sha256': sha(Path(__file__))}
    (OUT / 'contract_validation.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({'planned_completions': 3000, 'validation': audit['passed'], 'counts': dict(counts)}))


if __name__ == '__main__':
    main()
