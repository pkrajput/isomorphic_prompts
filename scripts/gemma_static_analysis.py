"""Recursive opcode summaries and saved-output audits under Python 3.14.10."""
from collections import Counter, defaultdict
from pathlib import Path
import ast
import csv
import dis
import json
import math
import re
import sys
import types
import warnings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/gemma_architecture_followup'
MODELS = ['gemma-4-31b-it', 'gemma-4-26b-a4b-it']
assert sys.version_info[:3] == (3, 14, 10)


def load(path): return [json.loads(l) for l in path.open()]
def key(g): return tuple(g[k] for k in ['model', 'dataset', 'condition', 'row_index', 'completion_index'])
def write(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def representation(code):
    if not code.strip(): return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            compile(code, '<saved-code>', 'exec')
            return ast.dump(ast.parse(code), include_attributes=False)
    except (SyntaxError, ValueError, TypeError): return None
def jsd(a, b):
    result = 0
    for op in a.keys() | b.keys():
        p, q = a.get(op, 0), b.get(op, 0); m = (p+q)/2
        if p: result += .5*p*math.log2(p/m)
        if q: result += .5*q*math.log2(q/m)
    return max(0, result)
def percentile(xs, q):
    xs = sorted(xs); k = (len(xs)-1)*q; i = int(k)
    return xs[i] + (xs[min(i+1,len(xs)-1)]-xs[i])*(k-i)
def fenced_blocks(raw):
    # Same closed explicit Python-block rule used in the recovered-output audit.
    marks = list(re.finditer(r'^\s*```([^\n`]*)\n?', raw, re.M))
    for i, mark in enumerate(marks[:-1]):
        tag = mark.group(1).strip().lower()
        if tag in ('python', 'py', 'python3') and marks[i+1].group(1).strip() == '':
            yield raw[mark.end():marks[i+1].start()].strip()


def main():
    generations = [g for m in MODELS for g in load(OUT / f'{m}.generations.jsonl')]
    outcomes = {key(r): r for r in load(OUT / 'test_outcomes.jsonl')}
    groups = defaultdict(list); code_cache = {}; entropy = []; centroid_parts = defaultdict(list)
    for g in generations:
        k = (g['model'], g['dataset'], g['condition'], g['row_index'])
        groups[k].append(g)
        code = g['generated_solution']
        if code not in code_cache:
            counts = Counter()
            try:
                if not code.strip(): raise ValueError('empty')
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore'); stack = [compile(code, '<saved-code>', 'exec')]
                while stack:
                    co = stack.pop(); counts.update(i.opname for i in dis.get_instructions(co))
                    stack.extend(c for c in co.co_consts if isinstance(c, types.CodeType))
            except (SyntaxError, ValueError, TypeError): counts = Counter()
            total = sum(counts.values())
            code_cache[code] = {op: n/total for op, n in counts.items()} if total else {}
        profile = code_cache[code]
        if profile:
            centroid_parts[k].append(profile)
            entropy.append({'Model': g['model'], 'Dataset': g['dataset'], 'Condition': g['condition'],
                            'RowIndex': g['row_index'], 'CompletionIndex': g['completion_index'],
                            'Pass': outcomes[key(g)]['pass'], 'Entropy': -sum(p*math.log2(p) for p in profile.values())})
    centroids = {}
    for k, profiles in centroid_parts.items():
        total = Counter()
        for profile in profiles: total.update(profile)
        centroids[k] = {op: n/len(profiles) for op, n in total.items()}
    pairs, summaries = [], []
    for model in MODELS:
        for ds in ['mbpp', 'effibench', 'bigobench']:
            for condition in ['ISO', 'Syn-20%', 'Syn-40%']:
                values = []
                rows = sorted(k[3] for k in groups if k[:3] == (model, ds, condition))
                for ri in rows:
                    original = centroids.get((model, ds, 'Original', ri))
                    changed = centroids.get((model, ds, condition, ri))
                    if not original or not changed: continue
                    value = jsd(original, changed); values.append(value)
                    pairs.append({'Model': model, 'Dataset': ds, 'Condition': condition, 'RowIndex': ri,
                                  'JSD': value, 'OriginalCompilable': len(centroid_parts[(model, ds, 'Original', ri)]),
                                  'ConditionCompilable': len(centroid_parts[(model, ds, condition, ri)])})
                summaries.append({'Model': model, 'Dataset': ds, 'Condition': condition, 'SelectedTasks': len(rows),
                                  'PairedCompilableTasks': len(values), 'MedianJSD': percentile(values,.5) if values else None,
                                  'P90JSD': percentile(values,.9) if values else None,
                                  'JSD_LE_001_Percent': 100*sum(v<=.01 for v in values)/len(values) if values else None})
    write('opcode_pairs.csv', pairs); write('opcode_summary.csv', summaries); write('entropy.csv', entropy)
    audits = []
    for model in MODELS:
        rows = sorted(k[3] for k in groups if k[:3] == (model, 'mbpp', 'Original'))
        eligible = [ri for ri in rows if all(outcomes[key(g)]['pass'] for g in groups[(model, 'mbpp', 'Original', ri)])]
        for condition in ['Syn-20%', 'Syn-40%']:
            counts = Counter(); hidden_tasks = set()
            for ri in eligible:
                og = groups[(model, 'mbpp', 'Original', ri)]
                known = {representation(g['generated_solution']) for g in og}; known.discard(None)
                for g in groups[(model, 'mbpp', condition, ri)]:
                    counts['completions'] += 1
                    fail = not outcomes[key(g)]['pass']; counts['failures'] += fail
                    unchanged = g['prompt_used'] == og[0]['prompt_used']
                    counts['unchanged_prompt_completions'] += unchanged
                    counts['unchanged_prompt_failures'] += unchanged and fail
                    code_ast = representation(g['generated_solution'])
                    if fail:
                        invalid = code_ast is None; counts['invalid_extracted_failures'] += invalid
                        raw_exact = any(representation(block) in known for block in fenced_blocks(g['raw_llm_output']))
                        counts['failed_raw_with_passing_original_ast'] += raw_exact
                        counts['overlap_invalid_and_raw_exact'] += raw_exact and invalid
                        hidden = raw_exact and code_ast not in known
                        counts['hidden_passing_original_ast'] += hidden
                        if hidden: hidden_tasks.add(ri)
            audits.append({'model': model, 'condition': condition, 'all_five_original_pass_tasks': len(eligible),
                           'selected_tasks': 50, 'hidden_ast_tasks': len(hidden_tasks), 'counts': dict(counts)})
    (OUT / 'synonym_audit.json').write_text(json.dumps(audits, indent=2) + '\n')
    (OUT / 'static_method.json').write_text(json.dumps({'python': sys.version, 'method': 'Recursively count module and all nested code objects, normalize per compilable completion, average completion vectors by task/condition, compute base-2 JSD against Original. Coverage uses compilable pairs only. Zero corrections to generated programs.', 'new_inference': False}, indent=2) + '\n')


if __name__ == '__main__': main()
