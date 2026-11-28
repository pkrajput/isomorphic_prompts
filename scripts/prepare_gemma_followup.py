"""Freeze matched task selection and reuse the archived prompts/oracles verbatim."""
import os
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import random

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get('EMSE_ARCHIVE_ROOT', str(ROOT)))
OUT = ROOT / 'evidence/gemma_architecture_followup'
CONDITIONS = [('Original', '', 'original'), ('ISO', '_iso', 'iso_affine'),
              ('Syn-20%', '_synonym_20', 'synonym_20'),
              ('Syn-40%', '_synonym_40', 'synonym_40')]
DATASETS = [('mbpp', 'mbpp'), ('effibench', 'Effibench'), ('bigobench', 'BigOBench')]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    manifest_path = OUT / 'design.json'
    if manifest_path.exists():
        print('Existing frozen design retained:', manifest_path)
        return
    mask = list(csv.DictReader((ROOT / 'manifests/io_cohort_manifest.csv').open()))
    selected, prompts, files = {}, [], []
    for di, (ds, top) in enumerate(DATASETS):
        rng = random.Random(42 + di)
        by_id = defaultdict(list)
        for row in mask:
            if row['Dataset'].lower() == ds and row['Decision'] == 'retain':
                by_id[row['RecordID']].append(int(row['RowIndex']))
        ids = rng.sample(sorted(by_id), 50)
        chosen = sorted((rng.choice(sorted(by_id[pid])), pid) for pid in ids)
        selected[ds] = [{'row_index': ri, 'problem_id': pid} for ri, pid in chosen]
        wanted = {ri for ri, _ in chosen}
        for condition, suffix, folder in CONDITIONS:
            gp, = (RAW / 'results/gemini-2.0-flash' / (ds + suffix) / 'generations').glob('*__n5.jsonl')
            dp, = (RAW / 'datasets' / top / folder).glob('*.jsonl')
            files.extend({'file': str(p.relative_to(RAW)), 'sha256': sha(p)} for p in [gp, dp])
            rows = [json.loads(line) for line in dp.open()]
            archived = {}
            for line in gp.open():
                g = json.loads(line)
                if g['row_index'] in wanted:
                    previous = archived.get(g['row_index'])
                    if previous:
                        assert previous['prompt_used'] == g['prompt_used'], 'Prompt variation in archived repetitions'
                    archived[g['row_index']] = g
            assert set(archived) == wanted
            for ri, pid in chosen:
                g, row = archived[ri], rows[ri]
                identity_field = {'mbpp': 'task_id', 'effibench': 'id', 'bigobench': 'problem_id'}[ds]
                assert str(row[identity_field]) == pid, (ds, ri, row[identity_field], pid)
                prompt = g['prompt_used']
                assert hashlib.sha256(prompt.encode()).hexdigest() == g['prompt_hash']
                oracle = dict(row)
                if condition == 'ISO':
                    assert row.get('tests_transformed')
                    if ds == 'mbpp': oracle['test_list'] = row['tests_transformed']
                    elif ds == 'effibench': oracle['generated_tests'] = row['tests_transformed']
                if ds == 'bigobench': oracle = row['tests_transformed'] if condition == 'ISO' else row['tests']
                prompts.append({'dataset': ds, 'condition': condition, 'row_index': ri,
                                'problem_id': pid, 'prompt': prompt, 'prompt_sha256': g['prompt_hash'],
                                'source_file': str(dp.relative_to(RAW)), 'oracle': oracle})
    (OUT / 'prompts_and_oracles.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in prompts))
    design = {'state': 'prepared; awaiting Neon final design', 'seed': 42,
              'models': ['gemma-4-31b-it', 'gemma-4-26b-a4b-it'],
              'tasks_per_dataset': 50, 'conditions': [c[0] for c in CONDITIONS],
              'completions_per_task_condition_model': 5, 'temperature': 0,
              'max_output_tokens': 4096, 'thinking_level': 'minimal',
              'planned_completions': len(prompts) * 5 * 2,
              'selection': 'Uniform sample of 50 distinct retained problem IDs per dataset; one uniformly selected retained row per chosen ID. Same tasks/prompts for both models. Selection precedes inference and uses no performance or opcode results.',
              'prompt_policy': 'Exact saved Gemini-2.0-Flash prompts; no additional instruction or contract repairs.',
              'extraction': 'Archived Python/py/unlabelled fence priority, longest block within first matching category; preserve full raw response separately.',
              'selected_tasks': selected, 'source_files': files,
              'payload_sha256': sha(OUT / 'prompts_and_oracles.jsonl')}
    manifest_path.write_text(json.dumps(design, indent=2) + '\n')
    print(json.dumps({'tasks': {k: len(v) for k, v in selected.items()}, 'unique_prompts': len(prompts), 'planned_completions': design['planned_completions']}))


if __name__ == '__main__': main()
