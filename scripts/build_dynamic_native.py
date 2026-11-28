"""Build the revision's native opcode counter for the selected CPython runtime."""
from pathlib import Path
import subprocess
import sys
import sysconfig
import shlex


def main():
    if sys.version_info[:3] != (3, 14, 10):
        raise SystemExit('The recorded dynamic analysis requires CPython 3.14.10')
    root = Path(__file__).resolve().parent
    output = root / ('dynamic_native' + sysconfig.get_config_var('EXT_SUFFIX'))
    command = shlex.split(sysconfig.get_config_var('LDSHARED'))
    command += ['-O3', '-fPIC', '-I' + sysconfig.get_path('include'), str(root / 'dynamic_native.c'), '-o', str(output)]
    subprocess.run(command, check=True)
    print(output)


if __name__ == '__main__':
    main()
