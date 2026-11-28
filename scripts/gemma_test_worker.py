"""Run the unchanged archived oracle with private file access and no networking."""
from pathlib import Path
from contextlib import nullcontext
import ctypes
import json
import os
import resource
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get('EMSE_ARCHIVE_ROOT', str(ROOT)))
sys.path.insert(0, str(RAW))
from unittests.unittest_mbpp import run_test as mbpp
from unittests.unittest_effibench import run_test as effi
from unittests.unittest_bigobench import run_test as bigo


def restrict_files(work):
    libc = ctypes.CDLL(None, use_errno=True)
    class Ruleset(ctypes.Structure):
        _fields_ = [('handled_access_fs', ctypes.c_uint64)]
    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int)]
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 3: raise RuntimeError('Landlock ABI >=3 required')
    handled = (1 << 15) - 1
    rule = Ruleset(handled)
    fd = libc.syscall(444, ctypes.byref(rule), ctypes.sizeof(rule), 0)
    if fd < 0: raise OSError(ctypes.get_errno(), 'Landlock ruleset')
    read = (1 << 0) | (1 << 2) | (1 << 3)
    try:
        for path, access in [('/usr', read), ('/lib', read), ('/lib64', read), (str(work), handled)]:
            if not Path(path).exists(): continue
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                entry = PathRule(access, parent)
                if libc.syscall(445, fd, 1, ctypes.byref(entry), 0) < 0:
                    raise OSError(ctypes.get_errno(), 'Landlock rule')
            finally: os.close(parent)
        if libc.prctl(38, 1, 0, 0, 0) != 0: raise RuntimeError('no_new_privs failed')
        if libc.syscall(446, fd, 0) < 0: raise OSError(ctypes.get_errno(), 'Landlock restriction')
    finally: os.close(fd)


def restrict_network():
    lib = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]; lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]; lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7fff0000)
    if not ctx: raise RuntimeError('seccomp initialization failed')
    try:
        for name in [b'socket', b'socketpair', b'connect', b'bind', b'listen', b'accept', b'accept4', b'ptrace', b'process_vm_readv', b'process_vm_writev']:
            number = lib.seccomp_syscall_resolve_name(name)
            if number >= 0 and lib.seccomp_rule_add(ctx, 0x50001, number, 0) != 0:
                raise RuntimeError('seccomp rule failed')
        if lib.seccomp_load(ctx) != 0: raise RuntimeError('seccomp loading failed')
    finally: lib.seccomp_release(ctx)


def main():
    request = json.load(sys.stdin)
    with nullcontext(request['work_dir']) as tmp:
        os.chdir(tmp)
        tempfile.tempdir = tmp
        os.environ.clear()
        os.environ.update(PATH='/usr/bin:/bin', TMPDIR=tmp, PYTHONHASHSEED='0')
        resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
        resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
        resource.setrlimit(resource.RLIMIT_FSIZE, (2**20, 2**20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        restrict_network()
        restrict_files(Path(tmp))
        result = {'mbpp': mbpp, 'effibench': effi, 'bigobench': bigo}[request['dataset']](request['code'], request['oracle'], timeout=10)
        print(json.dumps(result))


if __name__ == '__main__': main()
