"""Trace saved MBPP programs on their saved assertions; no inference or repairs.

Only the generated compilation unit and its nested Python code objects are
instrumented. Test code, imports and library internals are excluded. Native call
names are retained separately. Results are local to each executed assertion.
"""
from collections import Counter, defaultdict
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import ctypes
import dis
import hashlib
import io
import json
import os
import resource
import signal
import sys
import types

from candidate_test_worker import restrict_network
from dynamic_native_collector import NativeCollector


def sandbox(work):
    libc = ctypes.CDLL(None, use_errno=True)
    class Ruleset(ctypes.Structure):
        _fields_ = [('handled_access_fs', ctypes.c_uint64)]
    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int)]
    assert libc.syscall(444, 0, 0, 1) >= 3
    handled = (1 << 15) - 1
    rule = Ruleset(handled)
    fd = libc.syscall(444, ctypes.byref(rule), ctypes.sizeof(rule), 0)
    if fd < 0: raise OSError(ctypes.get_errno(), 'Landlock ruleset')
    read = 1 | 4 | 8
    try:
        for path, access in [('/usr', read), ('/lib', read), ('/lib64', read),
                             (sys.base_prefix, read), (str(work), handled)]:
            if not Path(path).exists(): continue
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                entry = PathRule(access, parent)
                if libc.syscall(445, fd, 1, ctypes.byref(entry), 0) < 0:
                    raise OSError(ctypes.get_errno(), 'Landlock rule')
            finally: os.close(parent)
        if libc.prctl(38, 1, 0, 0, 0) != 0: raise RuntimeError('no_new_privs')
        if libc.syscall(446, fd, 0) < 0: raise OSError(ctypes.get_errno(), 'Landlock')
    finally: os.close(fd)
    restrict_network()


class TraceLimit(BaseException):
    pass


class Collector:
    def __init__(self, unit):
        self.units = []
        self.maps = {}
        self.static = Counter()
        stack = [unit]
        while stack:
            code = stack.pop()
            self.units.append(code)
            ins = list(dis.get_instructions(code, adaptive=False))
            self.static.update(i.opname for i in ins)
            self.maps[code] = {i.offset: (i.opname, i.positions.lineno,
                                        i.opname + ':' + i.argrepr if i.opname in ('BINARY_OP', 'COMPARE_OP') else i.opname)
                               for i in dis.get_instructions(code, adaptive=False, show_caches=True)}
            stack.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
        self.reset()

    def reset(self):
        self.counts = Counter()
        self.refined = Counter()
        self.bigrams = Counter()
        self.calls = Counter()
        self.by_line = defaultdict(Counter)
        self.by_function = defaultdict(Counter)
        self.sequence = hashlib.sha256()
        self.previous = None
        self.prefix = []
        self.n = 0

    def instruction(self, code, offset):
        op, line, refined = self.maps[code][offset]
        self.n += 1
        if self.n > 1_000_000: raise TraceLimit('one million instruction limit')
        self.counts[op] += 1
        self.refined[refined] += 1
        self.by_line[str(line)][op] += 1
        self.by_function[code.co_qualname][op] += 1
        if self.previous is not None: self.bigrams[self.previous + ' -> ' + op] += 1
        self.previous = op
        self.sequence.update(op.encode() + b'\0')
        if len(self.prefix) < 32: self.prefix.append(op)

    def call(self, code, offset, function, arg0):
        # Python function names can change innocuously; the separate call channel
        # records library/native targets and labels generated Python calls alike.
        if isinstance(function, types.FunctionType) and function.__code__ in self.maps:
            name = '<generated-python>'
        else:
            name = str(getattr(function, '__module__', '') or '') + '.' + str(getattr(function, '__qualname__', type(function).__name__))
        self.calls[name] += 1

    def result(self):
        return {'instruction_count': sum(self.counts.values()), 'opcodes': dict(self.counts),
                'refined_opcodes': dict(self.refined), 'bigrams': dict(self.bigrams),
                'calls': dict(self.calls), 'by_line': dict(self.by_line),
                'by_function': dict(self.by_function), 'sequence_sha256': self.sequence.hexdigest(),
                'sequence_prefix': self.prefix}

    def start(self):
        mon = sys.monitoring
        mon.use_tool_id(3, 'emse-dynamic-pilot')
        mon.register_callback(3, mon.events.INSTRUCTION, self.instruction)
        mon.register_callback(3, mon.events.CALL, self.call)
        for code in self.units:
            mon.set_local_events(3, code, mon.events.INSTRUCTION | mon.events.CALL)

    def stop(self):
        sys.monitoring.free_tool_id(3)


def alarm(*args):
    raise TraceLimit('per-test wall-time tracing limit')


def main():
    assert sys.version_info[:3] == (3, 14, 10)
    request = json.load(sys.stdin)
    os.chdir(request['work_dir'])
    os.environ.clear()
    os.environ.update(PATH='/usr/bin:/bin', TMPDIR=request['work_dir'], PYTHONHASHSEED='0')
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (35, 35))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8*1024**2, 8*1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sandbox(Path(request['work_dir']))
    signal.signal(signal.SIGALRM, alarm)
    result = {'state': 'ready', 'python': sys.version, 'tests': [], 'pass': False}
    if not request['code'].strip():
        result.update(state='empty_code',error='Archived harness skips empty generated solutions before execution')
        print(json.dumps(result)); return
    try:
        unit = compile(request['code'], '<saved-generated-program>', 'exec')
    except (SyntaxError, ValueError) as error:
        result.update(state='compile_error', error=str(error)[:300])
        print(json.dumps(result)); return
    if request.get('native_counter', False):
        collector = NativeCollector(unit)
    else:
        collector = Collector(unit)
        result['static_opcodes'] = dict(collector.static)
    ns = {'__name__': '__main__'}
    imports = 'from typing import *\nimport math\nimport collections\nimport itertools\nimport functools\nimport heapq\nimport bisect\nimport re\n'
    imports += '\n'.join(request['oracle'].get('test_imports', []))
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            exec(compile(imports, '<harness-imports>', 'exec'), ns)
            collector.start()
            signal.alarm(10)
            try: exec(unit, ns)
            finally: signal.alarm(0)
            result['initialization'] = collector.result()
            for i, assertion in enumerate(request['oracle']['test_list']):
                collector.reset()
                status, error = 'success', ''
                signal.alarm(10)
                try: exec(compile(assertion, '<saved-oracle>', 'exec'), ns)
                except BaseException as exc:
                    status, error = ('trace_limit' if isinstance(exc, TraceLimit) else 'test_failure'), type(exc).__name__ + ': ' + str(exc)[:300]
                finally: signal.alarm(0)
                result['tests'].append({'index': i, 'status': status, 'error': error, **collector.result()})
                if status != 'success': break  # Same stop-on-failure rule as archived MBPP.
        result['pass'] = bool(result['tests']) and len(result['tests']) == len(request['oracle']['test_list']) and all(t['status'] == 'success' for t in result['tests'])
        result['state'] = 'success' if result['pass'] else 'test_failure'
    except BaseException as exc:
        result.update(state='initialization_error', error=type(exc).__name__ + ': ' + str(exc)[:300], initialization=collector.result())
    finally:
        signal.alarm(0)
        if sys.monitoring.get_tool(3): collector.stop()
    print(json.dumps(result))


if __name__ == '__main__': main()
