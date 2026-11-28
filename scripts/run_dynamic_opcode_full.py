"""Trace all recovered retained records and all five saved completions.

An on-disk cache executes identical source + exact oracle once, preserving every
observation and its multiplicity in the exported results. No API requests.
"""
import sys
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import time
import zlib

ROOT=Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get('EMSE_ARCHIVE_ROOT', str(ROOT)))
OUT=ROOT/'evidence/dynamic_opcode_full'
PY=os.environ.get('EMSE_PYTHON314', sys.executable)
MODELS=['gemini-2.0-flash','gemini-2.5-flash','codestral-22b','starcoder2-15b','codellama-13b']
DATASETS={'bigobench':'BigOBench','effibench':'Effibench','mbpp':'mbpp'}
CONDITIONS=[('Original','','original'),('ISO','_iso','iso_affine'),('Syn-20%','_synonym_20','synonym_20'),('Syn-40%','_synonym_40','synonym_40')]


def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def digest(data):return hashlib.sha256(data).hexdigest()


def connect():
    OUT.mkdir(exist_ok=True)
    db=sqlite3.connect(OUT/'traces.sqlite3')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS oracles (hash TEXT PRIMARY KEY,payload BLOB NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY,dataset TEXT,code TEXT,oracle_hash TEXT,state TEXT DEFAULT "pending",result BLOB,wall_seconds REAL)')
    db.execute('CREATE TABLE IF NOT EXISTS observations (model TEXT,dataset TEXT,condition TEXT,row_index INTEGER,completion_index INTEGER,record_id TEXT,saved_pass INTEGER,job_id TEXT,PRIMARY KEY(model,dataset,condition,row_index,completion_index))')
    db.execute('CREATE INDEX IF NOT EXISTS obs_job ON observations(job_id)')
    db.execute('CREATE INDEX IF NOT EXISTS job_state ON jobs(state)')
    db.commit();return db


def prepare(db):
    if db.execute('SELECT 1 FROM metadata WHERE key="prepared"').fetchone():return
    assert db.execute('SELECT count(*) FROM observations').fetchone()[0]==0,'Incomplete preparation requires explicit recovery'
    mask={(r['Dataset'].lower(),int(r['RowIndex'])):r for r in csv.DictReader((ROOT/'manifests/io_cohort_manifest.csv').open()) if r['Decision']=='retain'}
    with (ROOT/'evidence/recovered_data/saved_outcomes.csv').open() as f:
        outcomes={(r['Model'],r['Dataset'],r['Condition'],int(r['RowIndex']),int(r['CompletionIndex'])):int(r['Pass']) for r in csv.DictReader(f) if r['Retained']=='1' and r['Condition'] in {c for c,s,d in CONDITIONS}}
    oracle_keys={};sources=[]
    for ds,top in DATASETS.items():
        for condition,suffix,folder in CONDITIONS:
            dp,=(RAW/'datasets'/top/folder).glob('*.jsonl')
            sources.append({'file':str(dp.relative_to(RAW)),'sha256':digest(dp.read_bytes())})
            for ri,line in enumerate(dp.open()):
                if (ds,ri) not in mask:continue
                row=json.loads(line)
                if ds=='mbpp':oracle={'test_list':row['tests_transformed'] if condition=='ISO' else row['test_list'],'test_imports':row.get('test_imports',[])}
                elif ds=='effibench':oracle={k:row[k] for k in ['generated_tests','test_runner_python3','starter_code_python3']};oracle['generated_tests']=row['tests_transformed'] if condition=='ISO' else row['generated_tests']
                else:oracle=row['tests_transformed'] if condition=='ISO' else row['tests']
                payload=encoded(oracle);key=digest(payload)
                db.execute('INSERT OR IGNORE INTO oracles VALUES (?,?)',(key,zlib.compress(payload,6)))
                oracle_keys[(ds,condition,ri)]=key
    for model in MODELS:
        for ds in DATASETS:
            for condition,suffix,folder in CONDITIONS:
                gp,=(RAW/'results'/model/(ds+suffix)/'generations').glob('*__n5.jsonl')
                sources.append({'file':str(gp.relative_to(RAW)),'sha256':digest(gp.read_bytes())})
                latest={}
                for line in gp.open():
                    row=json.loads(line)
                    if (ds,row['row_index']) in mask:latest[(row['row_index'],row['completion_index'])]=row['generated_solution']
                expected=sum(d==ds for d,ri in mask)*5
                assert len(latest)==expected,(model,ds,condition,len(latest),expected)
                for (ri,ci),code in sorted(latest.items()):
                    oracle_hash=oracle_keys[(ds,condition,ri)]
                    # Random/time-dependent source gets its own execution identity.
                    isolated=any(token in code for token in ['import random','from random','import secrets','from secrets','time.time(','time_ns(','urandom('])
                    salt=f'{model}/{condition}/{ri}/{ci}' if isolated else ''
                    job=digest(encoded([ds,code,oracle_hash,'native-v1',salt]))
                    db.execute('INSERT OR IGNORE INTO jobs(id,dataset,code,oracle_hash) VALUES (?,?,?,?)',(job,ds,code,oracle_hash))
                    saved=outcomes[(model,ds,condition,ri,ci)]
                    db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?,?)',(model,ds,condition,ri,ci,mask[(ds,ri)]['RecordID'],saved,job))
                print('Prepared',model,ds,condition,len(latest),flush=True)
    count=db.execute('SELECT count(*) FROM observations').fetchone()[0]
    assert count==118400
    design={'scope':'All recovered retained records, all five saved completion indices, four conditions, five models, three datasets.',
        'models':MODELS,'datasets':list(DATASETS),'conditions':[c for c,s,d in CONDITIONS],
        'cohorts':{ds:sum(d==ds for d,ri in mask) for ds in DATASETS},'observations':count,
        'unique_execution_jobs':db.execute('SELECT count(*) FROM jobs').fetchone()[0],
        'selection':'No task sampling. Latest saved generation per identity; exact validated I/O-retention mask. All five completions retained as observations.',
        'cache':'Identical source + identical effective saved test oracle executed once; all observation weights preserved. Obvious random/time-dependent source identities are executed separately.',
        'runtime':'CPython 3.14.10, sys.monitoring.INSTRUCTION with native opcode counter. Opcode mapping is dis.get_instructions(adaptive=False); source region excludes test runners and library internals.',
        'limits':'MBPP: 10 s/assertion. I/O: 20 s/test and 180 s/suite; whole worker 205 s. Limits are recorded as missing/censored trace coverage, never as new paper performance measurements.',
        'new_model_calls':0,'sources':sources}
    (OUT/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    db.execute('INSERT INTO metadata VALUES (?,?)',('prepared',json.dumps(design)));db.commit()


def execute(job):
    job_id,ds,code,oracle_blob=job
    start=time.monotonic()
    worker='dynamic_opcode_worker.py' if ds=='mbpp' else 'dynamic_opcode_io_worker.py'
    with tempfile.TemporaryDirectory(prefix='emse-full-trace-') as tmp:
        request={'code':code,'dataset':ds,'oracle':json.loads(zlib.decompress(oracle_blob)),
                 'native_counter':True,'work_dir':tmp}
        try:
            proc=subprocess.run([PY,str(ROOT/'scripts'/worker)],input=json.dumps(request),text=True,capture_output=True,
                                timeout=205,env={'PATH':'/usr/bin:/bin','PYTHONHASHSEED':'0','TMPDIR':tmp},start_new_session=True)
            if proc.returncode:result={'state':'worker_error','pass':False,'tests':[],'returncode':proc.returncode,'stderr':proc.stderr[-1200:]}
            else:result=json.loads(proc.stdout)
        except subprocess.TimeoutExpired:
            result={'state':'worker_timeout','pass':False,'tests':[]}
    return job_id,result,time.monotonic()-start


def write_status(db,state='tracing'):
    total,done=db.execute('SELECT count(*),sum(state != "pending") FROM jobs').fetchone()
    observations=db.execute('SELECT count(*) FROM observations').fetchone()[0]
    traced=db.execute('SELECT count(*) FROM observations o JOIN jobs j ON o.job_id=j.id WHERE j.state != "pending"').fetchone()[0]
    result={'state':state,'jobs_completed':done or 0,'jobs_total':total,
            'observations_completed':traced,'observations_total':observations,
            'states':dict(db.execute('SELECT state,count(*) FROM jobs GROUP BY state').fetchall())}
    tmp=OUT/'status.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');os.replace(tmp,OUT/'status.json')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--workers',type=int,default=16)
    args=parser.parse_args();db=connect();prepare(db)
    if args.prepare_only:print(json.dumps(write_status(db,'prepared')));return
    # The lightweight queue contains IDs; large oracles are loaded only when a
    # worker slot is free. Execution records are compressed in the SQLite cache.
    pending=[r[0] for r in db.execute('SELECT id FROM jobs WHERE state="pending" ORDER BY dataset,id')]
    iterator=iter(pending);futures={};finished=0;last=time.monotonic()
    def submit_one(pool):
        try:key=next(iterator)
        except StopIteration:return False
        row=db.execute('SELECT j.id,j.dataset,j.code,o.payload FROM jobs j JOIN oracles o ON j.oracle_hash=o.hash WHERE j.id=?',(key,)).fetchone()
        futures[pool.submit(execute,row)]=key;return True
    write_status(db)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in range(args.workers*2):
            if not submit_one(pool):break
        while futures:
            completed,_=wait(futures,timeout=10,return_when=FIRST_COMPLETED)
            for future in completed:
                del futures[future]
                key,result,elapsed=future.result()
                db.execute('UPDATE jobs SET state=?,result=?,wall_seconds=? WHERE id=?',(result['state'],zlib.compress(encoded(result),6),elapsed,key))
                finished+=1;submit_one(pool)
            if finished%50==0 or time.monotonic()-last>10:
                db.commit();state=write_status(db);last=time.monotonic()
                print(json.dumps(state),flush=True)
    db.commit();state=write_status(db,'complete');print(json.dumps(state),flush=True)


if __name__=='__main__':main()
