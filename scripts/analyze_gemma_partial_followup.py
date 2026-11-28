"""Score partial-contract completions and compare them with saved paired baselines."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import time

import numpy as np
import analyze_gemma_followup as base

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'evidence/gemma_architecture_followup'
OUT = ROOT / 'evidence/gemma_partial_contract_followup'
MODELS = ['gemma-4-31b-it', 'gemma-4-26b-a4b-it']
CONDITIONS = ['Original', 'ISO', 'Enc-only', 'Dec-only']


def save(name, value):
    tmp = OUT / (name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(OUT / name)


def calibrate():
    checks = []
    # f(x)=x+1: encoding and decoding must give distinct, predictable answers.
    for ds in ['mbpp', 'effibench', 'bigobench']:
        for condition in ['Enc-only', 'Dec-only']:
            expression = '2 * (x + 1) - 94' if condition == 'Enc-only' else '(x + 94) // 2 + 1'
            wrong = '(x + 94) // 2 + 1' if condition == 'Enc-only' else '2 * (x + 1) - 94'
            inp, expected = (3, -86) if condition == 'Enc-only' else (-88, 4)
            if ds == 'mbpp':
                oracle = {'test_list': [f'assert solve({inp}) == {expected}'], 'test_imports': []}
                template = 'def solve(x):\n    return EXPRESSION\n'
            else:
                pairs = [{'input': str(inp) + '\n', 'output': str(expected) + '\n'}]
                template = 'x = int(input())\nprint(EXPRESSION)\n'
                oracle = ({'generated_tests': json.dumps(pairs), 'test_runner_python3': '==Code Submission==',
                           'starter_code_python3': ''} if ds == 'effibench' else {'public_tests': pairs, 'private_tests': []})
            for label, expr, should_pass in [('correct', expression, True), ('wrong_side', wrong, False)]:
                g = {'model': 'harness-calibration', 'dataset': ds, 'condition': condition,
                     'row_index': -1, 'problem_id': 'synthetic-x-plus-one', 'completion_index': 0,
                     'generated_solution': template.replace('EXPRESSION', expr)}
                result = base.test(g, oracle)
                assert result['pass'] == should_pass, result
                checks.append({'dataset': ds, 'condition': condition, 'case': label, 'status': result['status']})
    save('harness_calibration.json', {'passed': True, 'checks': checks,
         'worker_sha256': hashlib.sha256((ROOT / 'scripts/gemma_test_worker.py').read_bytes()).hexdigest()})
    print('Harness calibration: 6 correct-side passes and 6 wrong-side rejections.', flush=True)


def score(prompts, design):
    generations = [g for m in MODELS for g in base.records(OUT / f'{m}.generations.jsonl')]
    assert len({base.identity(g) for g in generations}) == len(generations)
    outcomes = {base.identity(r): r for r in base.records(OUT / 'test_outcomes.jsonl')}
    todo = []
    for g in generations:
        p = prompts[(g['dataset'], g['condition'], g['row_index'])]
        assert g['prompt_sha256'] == p['prompt_sha256']
        assert g['problem_id'] == p['problem_id']
        assert hashlib.sha256(g['prompt_used'].encode()).hexdigest() == p['prompt_sha256']
        if base.identity(g) not in outcomes:
            todo.append(g)
        else:
            assert hashlib.sha256(g['generated_solution'].encode()).hexdigest() == outcomes[base.identity(g)]['code_sha256']
    with (OUT / 'test_outcomes.jsonl').open('a') as stream, ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(base.test, g, prompts[(g['dataset'], g['condition'], g['row_index'])]['oracle']) for g in todo]
        for future in as_completed(futures):
            result = future.result()
            stream.write(json.dumps(result) + '\n'); stream.flush()
            outcomes[base.identity(result)] = result
    status = {'generations_saved': len(generations), 'outcomes_scored': len(outcomes),
              'planned_completions': design['planned_completions'],
              'complete': len(generations) == len(outcomes) == design['planned_completions'],
              'harness_timeouts': sum(r['status'] == 'harness_timeout' for r in outcomes.values())}
    save('analysis_status.json', status)
    print(json.dumps(status), flush=True)
    return status, outcomes


def summarize(design, outcomes):
    assert hashlib.sha256((BASE / 'test_outcomes.jsonl').read_bytes()).hexdigest() == design['baseline_outcomes_sha256']
    selected = {ds: {r['row_index'] for r in tasks} for ds, tasks in design['selected_tasks'].items()}
    baseline = {}
    duplicate_baseline_records = 0
    for r in base.records(BASE / 'test_outcomes.jsonl'):
        if r['condition'] not in ('Original', 'ISO') or r['row_index'] not in selected[r['dataset']]:
            continue
        key = base.identity(r)
        if key in baseline:
            assert all(r[k] == baseline[key][k] for k in ['problem_id', 'code_sha256', 'status', 'pass']), (
                'Conflicting repeated baseline outcome', key)
            duplicate_baseline_records += 1
        else:
            baseline[key] = r
    # The archived append-only baseline log includes repeated scoring records.
    # Count each generation once, after verifying every duplicate agrees.
    rows = list(outcomes.values()) + list(baseline.values())
    assert len(rows) == len({base.identity(r) for r in rows}) == 6000
    groups = defaultdict(list)
    for r in rows:
        groups[(r['model'], r['dataset'], r['condition'], r['row_index'])].append(r)
    fractions = {}
    for key, values in groups.items():
        assert len(values) == 5 and {r['completion_index'] for r in values} == set(range(5))
        fractions[key] = 100 * sum(r['pass'] for r in values) / 5
    scores, intervals = [], []
    vectors = {}
    for ds, tasks in design['selected_tasks'].items():
        for model in MODELS:
            for condition in CONDITIONS:
                values = np.array([fractions[(model, ds, condition, t['row_index'])] for t in tasks])
                vectors[(model, ds, condition)] = values
                ci = base.ci(values, 42)
                scores.append({'Model': model, 'Dataset': ds, 'Condition': condition,
                               'Tasks': len(tasks), 'Completions': len(tasks) * 5,
                               'Pass1': float(values.mean()), 'CI_Lo': ci['CI_Lo'], 'CI_Hi': ci['CI_Hi']})
            for a, b in [('ISO', 'Original'), ('Enc-only', 'Original'), ('Dec-only', 'Original'),
                         ('Enc-only', 'Dec-only'), ('ISO', 'Enc-only'), ('ISO', 'Dec-only')]:
                intervals.append({'Comparison': f'{a} - {b}', 'Model': model, 'Dataset': ds,
                                  'Tasks': len(tasks), **base.ci(vectors[(model, ds, a)] - vectors[(model, ds, b)], 42)})
        for condition in CONDITIONS:
            intervals.append({'Comparison': 'Dense - MoE / ' + condition, 'Model': 'Gemma4 paired',
                              'Dataset': ds, 'Tasks': len(tasks),
                              **base.ci(vectors[(MODELS[0], ds, condition)] - vectors[(MODELS[1], ds, condition)], 43)})
    base.OUT = OUT
    base.write_csv('pass1.csv', scores)
    base.write_csv('paired_intervals.csv', intervals)
    save('verified_summary.json', {'state': 'complete', 'new_completions': 3000,
         'reused_original_iso_completions': 3000, 'models': MODELS, 'tasks_per_dataset': 50,
         'identical_duplicate_baseline_score_records': duplicate_baseline_records,
         'conditions': CONDITIONS, 'scores': 'pass1.csv', 'intervals': 'paired_intervals.csv',
         'bootstrap_replicates': 10000, 'baseline_design': str(BASE / 'design.json'),
         'note': 'New one-sided contracts; original worked examples retained as in saved Full ISO. No manuscript or dashboard edits.'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    if args.calibrate:
        calibrate()
        return
    with (OUT / 'analysis.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        design = json.loads((OUT / 'design.json').read_text())
        assert hashlib.sha256((OUT / 'prompts_and_oracles.jsonl').read_bytes()).hexdigest() == design['payload_sha256']
        prompts = {(r['dataset'], r['condition'], r['row_index']): r
                   for r in base.records(OUT / 'prompts_and_oracles.jsonl')}
        while True:
            status, outcomes = score(prompts, design)
            if status['complete']:
                assert not status['harness_timeouts'], 'Resolve whole-harness timeouts before final summary'
                summarize(design, outcomes)
                save('watcher_status.json', {'state': 'complete', 'scored': len(outcomes),
                                            'summary': 'verified_summary.json'})
                return
            if not args.watch:
                return
            states = [json.loads(p.read_text()) for m in MODELS if (p := OUT / f'{m}.status.json').exists()]
            if any(s['state'].startswith('blocked:') for s in states):
                save('watcher_status.json', {'state': 'needs attention', 'runs': states})
                return
            save('watcher_status.json', {'state': 'watching', 'scored': len(outcomes)})
            time.sleep(60)


if __name__ == '__main__':
    main()
