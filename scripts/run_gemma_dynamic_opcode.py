"""Replay saved Gemma outputs through the established dynamic opcode workers.

Uses a separate database, validates exact generation/outcome identities, and
reuses an existing execution only for an identical source and effective oracle.
No model calls, source repairs, or changes to saved performance outcomes.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sqlite3
import zlib

import run_dynamic_opcode_full as runner

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'evidence/gemma_architecture_followup'
OUT=SOURCE/'dynamic'
HISTORICAL=ROOT/'evidence/dynamic_opcode_full'


def identity(row):
    return tuple(row[k] for k in ['model','dataset','condition','row_index','completion_index'])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(db):
    if db.execute('SELECT 1 FROM metadata WHERE key="prepared"').fetchone():return
    assert db.execute('SELECT count(*) FROM observations').fetchone()[0]==0
    original=json.loads((SOURCE/'design.json').read_text())
    assert sha(SOURCE/'prompts_and_oracles.jsonl')==original['payload_sha256']
    assert json.loads((SOURCE/'analysis_status.json').read_text())['complete']
    outcomes={};duplicate_outcomes=0
    for line in (SOURCE/'test_outcomes.jsonl').open():
        row=json.loads(line);key=identity(row)
        if key in outcomes:
            assert all(outcomes[key][k]==row[k] for k in ['code_sha256','pass','status']),key
            duplicate_outcomes+=1
        outcomes[key]=row
    prompts={}
    for line in (SOURCE/'prompts_and_oracles.jsonl').open():
        row=json.loads(line);ds=row['dataset'];o=row['oracle']
        if ds=='mbpp':oracle={'test_list':o['test_list'],'test_imports':o.get('test_imports',[])}
        elif ds=='effibench':oracle={k:o[k] for k in ['generated_tests','test_runner_python3','starter_code_python3']}
        else:oracle=o
        payload=runner.encoded(oracle);oh=runner.digest(payload)
        db.execute('INSERT OR IGNORE INTO oracles VALUES (?,?)',(oh,zlib.compress(payload,6)))
        key=(ds,row['condition'],row['row_index'])
        assert key not in prompts
        prompts[key]=(oh,row['prompt_sha256'],str(row['problem_id']))
    models=original['models'];counts=Counter();seen=set();files=[]
    old=sqlite3.connect(f'file:{HISTORICAL/"traces.sqlite3"}?mode=ro',uri=True)
    reused=set()
    for model in models:
        path=SOURCE/f'{model}.generations.jsonl';files.append({'file':str(path.relative_to(ROOT)),'sha256':sha(path)})
        for line in path.open():
            g=json.loads(line);key=identity(g);assert key not in seen;seen.add(key)
            assert g['model']==model and 0<=g['completion_index']<5
            oh,ph,pid=prompts[(g['dataset'],g['condition'],g['row_index'])]
            code=g['generated_solution'];ds=g['dataset'];saved=outcomes[key]
            assert g['prompt_sha256']==ph and str(g['problem_id'])==pid
            assert hashlib.sha256(g['prompt_used'].encode()).hexdigest()==ph
            assert hashlib.sha256(code.encode()).hexdigest()==saved['code_sha256']
            isolated=any(token in code for token in ['import random','from random','import secrets','from secrets','time.time(','time_ns(','urandom('])
            salt=f"{model}/{g['condition']}/{g['row_index']}/{g['completion_index']}" if isolated else ''
            job=runner.digest(runner.encoded([ds,code,oh,'native-v1',salt]))
            inserted=db.execute('INSERT OR IGNORE INTO jobs(id,dataset,code,oracle_hash) VALUES (?,?,?,?)',(job,ds,code,oh)).rowcount
            if inserted:
                previous=old.execute('SELECT state,result,wall_seconds FROM jobs WHERE id=? AND state!="pending"',(job,)).fetchone()
                if previous:
                    db.execute('UPDATE jobs SET state=?,result=?,wall_seconds=? WHERE id=?',(*previous,job));reused.add(job)
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?,?)',(*key[:3],g['row_index'],g['completion_index'],pid,int(saved['pass']),job))
            counts[(model,ds,g['condition'])]+=1
    old.close()
    assert len(seen)==len(outcomes)==original['planned_completions']==6000
    assert len(counts)==24 and set(counts.values())=={250}
    cohorts={ds:len(tasks) for ds,tasks in original['selected_tasks'].items()}
    design={'models':models,'datasets':list(cohorts),'conditions':original['conditions'],
        'cohorts':cohorts,'observations':len(seen),'unique_execution_jobs':db.execute('SELECT count(*) FROM jobs').fetchone()[0],
        'cache_hits_from_historical_trace':len(reused),'source_design':str(SOURCE/'design.json'),
        'selected_tasks':original['selected_tasks'],'selection':original['selection'],
        'runtime':'CPython 3.14.10, same native counter and workers as historical full-cohort analysis.',
        'test_scope':'Full saved suites for passing eligibility; shared public/private BigOBench test slots for entropy and JSD. No test or code repairs.',
        'new_model_calls':0,'sources':files,'payload_sha256':original['payload_sha256'],
        'outcomes_sha256':sha(SOURCE/'test_outcomes.jsonl'),
        'identical_duplicate_score_rows':duplicate_outcomes}
    (OUT/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    db.execute('INSERT INTO metadata VALUES (?,?)',('prepared',json.dumps(design)));db.commit()
    print(json.dumps({'observations':len(seen),'unique_jobs':design['unique_execution_jobs'],'cached':len(reused)}),flush=True)


if __name__=='__main__':
    runner.OUT=OUT
    runner.prepare=prepare
    runner.main()
