"""Trace EffiBench/BigOBench using archived composition and I/O comparisons.

Each test gets a fresh fork and real stdin/stdout file descriptors. Only
instructions originating in the submitted code region are counted.
"""
from pathlib import Path
import json
import os
import resource
import signal
import sys
import time

from dynamic_opcode_worker import Collector, TraceLimit, alarm, sandbox
from dynamic_native_collector import NativeCollector

IMPORTS = 'import sys\nimport math\nfrom typing import *\nimport collections\nimport itertools\nimport functools\nimport heapq\nimport bisect\n\n'


def compose(request):
    code, oracle = request['code'], request['oracle']
    if request['dataset'] == 'effibench':
        tests = json.loads(oracle.get('generated_tests', '[]'))
        runner = oracle.get('test_runner_python3', '')
        starter = oracle.get('starter_code_python3', '')
        submission = code
        if starter:
            lines = starter.strip().splitlines()
            if lines and lines[0].strip() not in code:
                submission = starter + '\n' + code
                if starter.strip().endswith(':') and not code.startswith((' ', '\t')):
                    last = next(line for line in reversed(starter.splitlines()) if line.strip())
                    indentation = last[:len(last)-len(last.lstrip(' \t'))] + '    '
                    submission = starter + '\n' + ''.join(indentation+line+'\n' for line in code.splitlines())
        if not isinstance(tests, list) or not tests or not runner:
            raise ValueError('Missing tests or runner')
        # Preserve the archived runner's literal .replace behavior, including
        # zero or multiple insertion sites. A runner with no insertion site
        # executes without the candidate and yields no generated-code trace.
        chunks = runner.split('==Code Submission==')
        full, regions = IMPORTS + chunks[0], []
        for chunk in chunks[1:]:
            start = full.count('\n')+1
            full += submission
            end = full.count('\n') + (not submission.endswith('\n'))
            regions.append((start,end))
            full += chunk
        assert full == IMPORTS + runner.replace('==Code Submission==',submission)
    else:
        tests = []
        for key in ['public_tests', 'private_tests', 'generated_tests', 'tests']:
            tests.extend(oracle.get(key, []))
        if not tests: raise ValueError('No tests found')
        prefix, submission = IMPORTS, code
        full = prefix + submission
        start = prefix.count('\n')+1
        end = full.count('\n') + (not submission.endswith('\n'))
        regions = [(start,end)]
    return full, tests, regions


class RegionCollector(Collector):
    def __init__(self, unit, regions):
        super().__init__(unit)
        self.allowed = {code: {offset for offset, (_, line, _) in mapping.items()
                              if line is not None and any(start <= line <= end for start,end in regions)}
                        for code, mapping in self.maps.items()}
    def instruction(self, code, offset):
        if offset in self.allowed[code]: super().instruction(code, offset)
    def call(self, code, offset, function, arg0):
        if offset in self.allowed[code]: super().call(code, offset, function, arg0)


def run_child(unit, collector, work):
    for fd, name, flags in [(0,'stdin.txt',os.O_RDONLY),(1,'stdout.txt',os.O_WRONLY|os.O_CREAT|os.O_TRUNC),(2,'stderr.txt',os.O_WRONLY|os.O_CREAT|os.O_TRUNC)]:
        opened = os.open(str(work/name),flags,0o600)
        os.dup2(opened,fd)
        if opened != fd: os.close(opened)
    sys.stdin = open(0,'r',encoding='utf-8',closefd=False)
    sys.stdout = open(1,'w',encoding='utf-8',closefd=False)
    sys.stderr = open(2,'w',encoding='utf-8',closefd=False)
    sys.argv = [str(work/'candidate.py')]
    resource.setrlimit(resource.RLIMIT_CPU,(25,25))
    signal.signal(signal.SIGALRM,alarm)
    status,error = 'executed',''
    collector.reset();collector.start();signal.alarm(20)
    try: exec(unit,{'__name__':'__main__','__file__':str(work/'candidate.py')})
    except SystemExit as exc:
        if exc.code not in (None,0):status,error='execution_error','SystemExit: '+str(exc.code)
    except BaseException as exc:
        status = 'trace_limit' if isinstance(exc,TraceLimit) else 'execution_error'
        error = type(exc).__name__+': '+str(exc)[:400]
    finally:
        signal.alarm(0);collector.stop()
    try:sys.stdout.flush();sys.stderr.flush()
    except BaseException as exc:status,error='execution_error',str(exc)[:400]
    (work/'trace.json').write_text(json.dumps({'status':status,'error':error,**collector.result()}))
    os._exit(0)


def main():
    assert sys.version_info[:3] == (3,14,10)
    request = json.load(sys.stdin)
    work = Path(request['work_dir'])
    os.chdir(work)
    os.environ.clear();os.environ.update(PATH='/usr/bin:/bin',TMPDIR=str(work),PYTHONHASHSEED='0')
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(32*1024**2,32*1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    sandbox(work)
    result={'state':'ready','python':sys.version,'tests':[],'pass':False}
    if not request['code'].strip():
        result.update(state='empty_code',error='Archived harness skips empty generated solutions before execution')
        print(json.dumps(result));return
    try:
        full, tests, regions = compose(request)
        result.update(submission_insertions=len(regions),submitted_line_regions=regions)
        (work/'candidate.py').write_text(full)
        unit=compile(full,str(work/'candidate.py'),'exec')
    except (SyntaxError,ValueError,TypeError,KeyError) as exc:
        result.update(state='compile_or_oracle_error',error=type(exc).__name__+': '+str(exc)[:400])
        print(json.dumps(result));return
    result.update(planned_tests=len(tests))
    collector=NativeCollector(unit,regions=regions) if request.get('native_counter',False) else RegionCollector(unit,regions)
    deadline=time.monotonic()+180
    for i,pair in enumerate(tests):
        if time.monotonic()>deadline:
            result['state']='suite_trace_limit';break
        (work/'stdin.txt').write_text(pair.get('input',''))
        (work/'trace.json').unlink(missing_ok=True)
        sys.stdout.flush();sys.stderr.flush()
        pid=os.fork()
        if pid==0:
            try:run_child(unit,collector,work)
            except BaseException:os._exit(70)
        child_status=None;until=time.monotonic()+23
        while time.monotonic()<until:
            done, child_status=os.waitpid(pid,os.WNOHANG)
            if done:break
            time.sleep(.003)
        else:
            os.kill(pid,signal.SIGKILL);os.waitpid(pid,0)
            child_status=None
        if child_status is None or not (work/'trace.json').exists():
            result['state']='trace_worker_error'
            result['error']='Per-test subprocess failed before returning a trace'
            break
        trace=json.loads((work/'trace.json').read_text())
        trace['index']=i
        if trace['status']=='executed':
            try:got=(work/'stdout.txt').read_text()
            except (UnicodeError,FileNotFoundError) as exc:
                trace.update(status='execution_error',error=str(exc)[:400])
            else:
                trace['status']='success' if got.strip()==pair.get('output','').strip() else 'test_failure'
                if trace['status']!='success':trace['error']='Output mismatch'
        result['tests'].append(trace)
        if trace['status']!='success':
            result['state']=trace['status'];break
    else:
        result['state']='success';result['pass']=True
    print(json.dumps(result))


if __name__=='__main__':main()
