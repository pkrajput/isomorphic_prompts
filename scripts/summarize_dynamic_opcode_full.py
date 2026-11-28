"""Full-cohort dynamic measurements with explicit replay and trace coverage."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import csv
import argparse
import hashlib
import json
import math
import sqlite3
import zlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/dynamic_opcode_full'


def write_csv(name,rows,fields=None):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def divergence(a,b):
    value=0.
    for key in a.keys() | b.keys():
        p,q=a.get(key,0),b.get(key,0);m=(p+q)/2
        if p:value+=.5*p*math.log2(p/m)
        if q:value+=.5*q*math.log2(q/m)
    return max(0.,min(1.,value))


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,default=OUT)
    args=parser.parse_args();OUT=args.data_dir.resolve()
    db=sqlite3.connect(f'file:{OUT/"traces.sqlite3"}?mode=ro',uri=True)
    assert db.execute('SELECT count(*) FROM jobs WHERE state="pending"').fetchone()[0]==0,'Wait for all executions'
    design=json.loads((OUT/'design.json').read_text())
    @lru_cache(maxsize=2048)
    def test_slots(oracle_hash,ds):
        oracle=json.loads(zlib.decompress(db.execute('SELECT payload FROM oracles WHERE hash=?',(oracle_hash,)).fetchone()[0]))
        if ds=='mbpp':return tuple(('assertion',i) for i in range(len(oracle['test_list'])))
        if ds=='effibench':return tuple(('test',i) for i in range(len(json.loads(oracle['generated_tests']))))
        return tuple((kind,i) for kind in ['public_tests','private_tests','generated_tests','tests'] for i in range(len(oracle.get(kind,[]))))
    @lru_cache(maxsize=128)
    def measurement(job):
        state,payload,oracle_hash,ds=db.execute('SELECT state,result,oracle_hash,dataset FROM jobs WHERE id=?',(job,)).fetchone()
        result=json.loads(zlib.decompress(payload))
        slots=test_slots(oracle_hash,ds)
        censored=('trace_limit' in state or state.startswith('worker_') or state=='trace_worker_error'
                  or result.get('error','').startswith(('TraceLimit:','MemoryError:'))
                  or any(t['status']=='trace_limit' or t.get('error','').startswith('MemoryError:') for t in result['tests']))
        entropies=[];profiles=[]
        for slot,t in zip(slots,result['tests']):
            n=sum(t['opcodes'].values());assert n==t['instruction_count']
            profile={op:c/n for op,c in t['opcodes'].items()} if n else None
            if profile and (ds!='bigobench' or slot[0] in ('public_tests','private_tests')):
                entropies.append(-sum(p*math.log2(p) for p in profile.values()))
            profiles.append(profile)
        passed=bool(result['pass']) and not censored
        if passed:
            assert all(t['status']=='success' for t in result['tests'])
            assert len(profiles)==len(slots)
        return {'state':state,'pass':passed,'censored':censored,'observed_tests':len(entropies),
                'no_candidate_in_runner':result.get('submission_insertions')==0,
                'entropy':sum(entropies)/len(entropies) if entropies and not censored else None,
                'test_slots':slots,
                'profiles':profiles if passed and profiles and all(p is not None for p in profiles) else None}

    entropy=[];coverage=[];pairs=[];pair_coverage=[];disagreements=[]
    for model in design['models']:
        for ds in design['datasets']:
            condition_centroids={}
            for condition in design['conditions']:
                observations=db.execute('SELECT row_index,completion_index,record_id,saved_pass,job_id FROM observations WHERE model=? AND dataset=? AND condition=? ORDER BY row_index,completion_index',(model,ds,condition)).fetchall()
                assert len(observations)==design['cohorts'][ds]*5
                counts=Counter();record_jobs=defaultdict(Counter)
                for ri,ci,pid,saved,job in observations:
                    r=measurement(job);counts['SavedCompletions']+=1;counts['ReplayPassing']+=r['pass'];counts['TraceCensored']+=r['censored']
                    counts['NoCandidateInRunner']+=r['no_candidate_in_runner']
                    if bool(saved)!=r['pass']:
                        counts['OutcomeDisagreements']+=1
                        disagreements.append({'Model':model,'Dataset':ds,'Condition':condition,'RowIndex':ri,'CompletionIndex':ci,'SavedPass':saved,'ReplayPass':int(r['pass']),'Censored':int(r['censored']),'State':r['state'],'JobID':job})
                    if r['entropy'] is not None:
                        counts['NonemptyUncensoredTrace']+=1
                        counts['PassingWithTrace']+=r['pass']
                        entropy.append({'Model':model,'Dataset':ds,'Condition':condition,'RowIndex':ri,'CompletionIndex':ci,'RecordID':pid,
                            'Status':'Pass' if r['pass'] else 'Fail','Entropy':r['entropy'],'ObservedTests':r['observed_tests'],'SavedPass':saved,'ReplayPass':int(r['pass'])})
                    else:counts['NoUsableTestTrace']+=1
                    if r['profiles'] is not None:record_jobs[ri][job]+=1
                centroids={}
                for ri,weights in record_jobs.items():
                    lengths={len(measurement(job)['profiles']) for job in weights}
                    assert len(lengths)==1,(model,ds,condition,ri,'passing suite length differs')
                    ntests=next(iter(lengths));n=sum(weights.values());sums=[Counter() for _ in range(ntests)]
                    for job,weight in weights.items():
                        for counter,profile in zip(sums,measurement(job)['profiles']):
                            for op,p in profile.items():counter[op]+=p*weight
                    profiles=[{op:p/n for op,p in counter.items()} for counter in sums]
                    assert all(abs(sum(p.values())-1)<1e-10 for p in profiles)
                    slots={measurement(job)['test_slots'] for job in weights};assert len(slots)==1
                    centroids[ri]={'profiles':profiles,'passing_completions':n,'test_slots':next(iter(slots))}
                condition_centroids[condition]=centroids
                coverage.append({'Model':model,'Dataset':ds,'Condition':condition,**{k:counts[k] for k in ['SavedCompletions','ReplayPassing','TraceCensored','OutcomeDisagreements','NonemptyUncensoredTrace','PassingWithTrace','NoUsableTestTrace','NoCandidateInRunner']},'RecordsWithPassingProfiles':len(centroids)})
            original=condition_centroids['Original']
            all_indices=[r[0] for r in db.execute('SELECT DISTINCT row_index FROM observations WHERE model=? AND dataset=?',(model,ds))]
            for condition in design['conditions'][1:]:
                other=condition_centroids[condition]
                for ri in all_indices:
                    a,b=original.get(ri),other.get(ri)
                    reason='included' if a and b else 'no complete passing Original trace' if not a else 'no complete passing condition trace'
                    matched=[]
                    if a and b:
                        other_positions={slot:i for i,slot in enumerate(b['test_slots'])}
                        matched=[(i,other_positions[slot]) for i,slot in enumerate(a['test_slots'])
                                 if slot in other_positions and (ds!='bigobench' or slot[0] in ('public_tests','private_tests'))]
                        if not matched:reason='no shared saved test slots'
                    pair_coverage.append({'Model':model,'Dataset':ds,'Condition':condition,'RowIndex':ri,'Decision':reason,
                        'OriginalPassingCompletions':a['passing_completions'] if a else 0,'ConditionPassingCompletions':b['passing_completions'] if b else 0,
                        'MatchedTests':len(matched),'OriginalTests':len(a['profiles']) if a else 0,'ConditionTests':len(b['profiles']) if b else 0})
                    if reason!='included':continue
                    values=[divergence(a['profiles'][i],b['profiles'][j]) for i,j in matched]
                    pairs.append({'Model':model,'Dataset':ds,'Condition':condition,'RowIndex':ri,'JSD':sum(values)/len(values),
                        'MatchedTests':len(values),'OriginalTests':len(a['profiles']),'ConditionTests':len(b['profiles']),
                        'OriginalPassingCompletions':a['passing_completions'],'ConditionPassingCompletions':b['passing_completions']})
            measurement.cache_clear()
            print('Summarized',model,ds,flush=True)
    assert sum(r['SavedCompletions'] for r in coverage)==design['observations']
    write_csv('entropy_plot_records.csv',entropy);write_csv('jsd_plot_records.csv',pairs)
    write_csv('coverage.csv',coverage);write_csv('pair_coverage.csv',pair_coverage)
    write_csv('outcome_disagreements.csv',disagreements,['Model','Dataset','Condition','RowIndex','CompletionIndex','SavedPass','ReplayPass','Censored','State','JobID'])
    report={'state':'complete','observations':design['observations'],'unique_executions':db.execute('SELECT count(*) FROM jobs').fetchone()[0],
        'cohorts':design['cohorts'],'entropy_observations':len(entropy),'paired_records':len(pairs),
        'outcome_disagreement_observations':len(disagreements),
        'uncensored_outcome_disagreements':sum(not r['Censored'] for r in disagreements),
        'censored_observations':sum(r['TraceCensored'] for r in coverage),
        'no_candidate_in_runner_observations':sum(r['NoCandidateInRunner'] for r in coverage),
        'figure_5':'One mean shared-test-trace entropy per saved completion; passing replays and all nonempty uncensored shared-test traces. BigOBench uses public/private tests in every condition; other datasets use their complete shared test lists. Failed suites stop at their first failed test. Observation multiplicities retained after exact source/oracle caching.',
        'figure_6':'At each record/condition, average normalized opcode vectors of complete passing replays separately for each saved test. Compare Original/condition test profiles by base-2 JSD, then average matched-test JSD. At least one complete passing replay per condition is required.',
        'difference_from_static':'The static figure uses all compilable completions; the dynamic JSD figure uses complete passing replays. Native library internals and harness instructions are excluded. Dynamic measurement is execution behavior under the saved tests.',
        'test_scope':'MBPP counts candidate instructions during each saved assertion, excluding module initialization. I/O datasets count candidate-region instructions during each fresh test process, including candidate initialization; archived runner instructions are excluded.',
        'test_alignment':'Match by test category and position. BigOBench ISO contains public/private tests; Original and synonym suites additionally contain generated tests. All BigOBench entropy/JSD comparisons use public/private tests only, giving ISO and synonym contrasts the same test workload. Other datasets use their complete shared test lists. Passing eligibility still uses each condition\'s full saved suite. No tests were added, removed or re-executed for alignment.',
        'paper_results_modified':False,'new_model_calls':0,
        'inputs':{'design_sha256':hashlib.sha256((OUT/'design.json').read_bytes()).hexdigest()}}
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
