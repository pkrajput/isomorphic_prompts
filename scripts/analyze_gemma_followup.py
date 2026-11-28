"""Score saved Gemma outputs and summarize the preselected paired experiment."""
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import subprocess
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/gemma_architecture_followup'
MODELS = ['gemma-4-31b-it', 'gemma-4-26b-a4b-it']
CONDITIONS = ['Original', 'ISO', 'Syn-20%', 'Syn-40%']
PY314 = Path(os.environ.get('EMSE_PYTHON314', sys.executable))


def records(path):
    if not path.exists(): return []
    result = []
    for line in path.read_text().splitlines():
        try: result.append(json.loads(line))
        except json.JSONDecodeError: break  # A live writer may still be flushing its last row.
    return result


def identity(g): return (g['model'], g['dataset'], g['condition'], g['row_index'], g['completion_index'])


def test(g, oracle):
    start = time.time()
    result = {k: g[k] for k in ['model', 'dataset', 'condition', 'row_index', 'problem_id', 'completion_index']}
    result['code_sha256'] = hashlib.sha256(g['generated_solution'].encode()).hexdigest()
    if not g['generated_solution'].strip():
        result.update(status='empty_code', stdout='', stderr='')
    else:
        with tempfile.TemporaryDirectory(prefix='emse-gemma-test-') as work:
            request = {'dataset': g['dataset'], 'code': g['generated_solution'], 'oracle': oracle, 'work_dir': work}
            try:
                p = subprocess.run(['/usr/bin/python3', '-I', str(ROOT / 'scripts/gemma_test_worker.py')],
                                   input=json.dumps(request), text=True, capture_output=True, timeout=180,
                                   env={'PATH': '/usr/bin:/bin'})
                if p.returncode:
                    raise RuntimeError('Harness failed: ' + p.stderr[-1000:])
                result.update(json.loads(p.stdout))
            except subprocess.TimeoutExpired:
                result.update(status='harness_timeout', stdout='', stderr='Whole harness exceeded 180 seconds')
    result['pass'] = result['status'] == 'success'
    result['elapsed_s'] = time.time() - start
    return result


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def ci(values, seed):
    values = np.array(values, dtype=float)
    rng = np.random.default_rng(seed)
    boot = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {'DifferencePP': float(values.mean()), 'CI_Lo': float(low), 'CI_Hi': float(high), 'BootstrapReplicates': 10000}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    design = json.loads((OUT / 'design.json').read_text())
    assert hashlib.sha256((OUT / 'prompts_and_oracles.jsonl').read_bytes()).hexdigest() == design['payload_sha256']
    prompts = {(p['dataset'], p['condition'], p['row_index']): p for p in records(OUT / 'prompts_and_oracles.jsonl')}
    generations = [g for m in MODELS for g in records(OUT / f'{m}.generations.jsonl')]
    assert len({identity(g) for g in generations}) == len(generations)
    outcomes = {identity(r): r for r in records(OUT / 'test_outcomes.jsonl')}
    todo = [g for g in generations if identity(g) not in outcomes]
    with (OUT / 'test_outcomes.jsonl').open('a') as stream, ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(test, g, prompts[(g['dataset'], g['condition'], g['row_index'])]['oracle']): g for g in todo}
        for future in as_completed(futures):
            result = future.result()
            stream.write(json.dumps(result) + '\n'); stream.flush()
            outcomes[identity(result)] = result
    state = {'generations_saved': len(generations), 'outcomes_scored': len(outcomes),
             'planned_completions': design['planned_completions'],
             'complete': len(generations) == design['planned_completions'],
             'harness_timeouts': sum(r['status'] == 'harness_timeout' for r in outcomes.values())}
    (OUT / 'analysis_status.json').write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(state), flush=True)
    if args.score_only or not state['complete']: return
    assert not state['harness_timeouts'], 'Resolve whole-harness timeouts before final inference'
    assert len(outcomes) == len(generations)
    groups = defaultdict(list)
    for g in generations:
        assert g['prompt_sha256'] == prompts[(g['dataset'], g['condition'], g['row_index'])]['prompt_sha256']
        groups[(g['model'], g['dataset'], g['condition'], g['row_index'])].append(g)
    fractions = {}
    diversity = []
    for key, gs in groups.items():
        assert len(gs) == 5 and {g['completion_index'] for g in gs} == set(range(5))
        fractions[key] = sum(outcomes[identity(g)]['pass'] for g in gs) / 5
        diversity.append(dict(zip(['Model', 'Dataset', 'Condition', 'RowIndex'], key),
                              Completions=5, DistinctCodeStrings=len({g['generated_solution'] for g in gs}),
                              NonemptyCompletions=sum(bool(g['generated_solution'].strip()) for g in gs)))
    write_csv('repeat_diversity.csv', diversity)
    scores, paired = [], []
    for ds, tasks in design['selected_tasks'].items():
        indices = [r['row_index'] for r in tasks]
        for model in MODELS:
            original = np.array([fractions[(model, ds, 'Original', ri)] * 100 for ri in indices])
            for condition in CONDITIONS:
                values = np.array([fractions[(model, ds, condition, ri)] * 100 for ri in indices])
                scores.append({'Model': model, 'Dataset': ds, 'Condition': condition, 'Tasks': len(indices),
                               'Completions': len(indices)*5, 'Pass1': float(values.mean())})
                if condition != 'Original':
                    paired.append({'Comparison': 'Condition - Original', 'Model': model, 'Dataset': ds,
                                   'Condition': condition, 'Tasks': len(indices), **ci(values-original, 42)})
        for condition in CONDITIONS + ['ISO drop']:
            vectors = []
            for model in MODELS:
                if condition == 'ISO drop':
                    vectors.append(np.array([(fractions[(model, ds, 'Original', ri)] - fractions[(model, ds, 'ISO', ri)]) * 100 for ri in indices]))
                else: vectors.append(np.array([fractions[(model, ds, condition, ri)] * 100 for ri in indices]))
            paired.append({'Comparison': 'Dense - MoE', 'Model': 'Gemma4 paired', 'Dataset': ds,
                           'Condition': condition, 'Tasks': len(indices), **ci(vectors[0]-vectors[1], 43)})
    write_csv('pass1.csv', scores); write_csv('paired_intervals.csv', paired)
    selected = {ds: {r['row_index'] for r in tasks} for ds, tasks in design['selected_tasks'].items()}
    existing = defaultdict(dict)
    with (ROOT / 'evidence/recovered_data/saved_outcomes.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['Condition'] in CONDITIONS and int(r['RowIndex']) in selected[r['Dataset']]:
                existing[(r['Model'], r['Dataset'], r['Condition'], int(r['RowIndex']))][int(r['CompletionIndex'])] = int(r['Pass'])
    baselines = []
    old_models = sorted({k[0] for k in existing})
    for model in old_models:
        for ds, ids in selected.items():
            for condition in CONDITIONS:
                values = [existing.get((model, ds, condition, ri), {}) for ri in ids]
                assert all(set(v) == set(range(5)) for v in values), (model, ds, condition, 'incomplete matched baseline')
                baselines.append({'Model': model, 'Dataset': ds, 'Condition': condition, 'Tasks': len(ids),
                                  'Completions': 5*len(ids), 'Pass1': float(np.mean([np.mean(list(v.values())) for v in values])*100)})
    write_csv('matched_historical_baselines.csv', baselines)
    assert PY314.exists(), 'Python 3.14.10 required for the final static opcode analysis'
    subprocess.run([str(PY314), str(ROOT / 'scripts/gemma_static_analysis.py')], check=True)
    report = {'state': 'complete', 'models': MODELS, 'tasks_per_dataset': 50, 'completions_per_model': 3000,
              'score_file': 'pass1.csv', 'paired_interval_file': 'paired_intervals.csv',
              'matched_historical_baselines': 'matched_historical_baselines.csv',
              'opcode_file': 'opcode_summary.csv', 'diversity_file': 'repeat_diversity.csv',
              'synonym_audit': 'synonym_audit.json', 'bootstrap_replicates': 10000,
              'generation_config': {k: design[k] for k in ['temperature', 'max_output_tokens', 'thinking_level']},
              'interpretation': 'Separate paired 50-task-per-dataset experiment. Full-cohort paper tables remain unchanged.'}
    (OUT / 'verified_summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__': main()
