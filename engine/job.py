"""Stop a Festival command and its children when the host closes the control pipe."""

import os
import select
import signal
import subprocess
import sys


def main(args):
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, start_new_session=True) as process:
        while process.poll() is None:
            if select.select([sys.stdin], [], [], 0.1)[0] and not os.read(sys.stdin.fileno(), 1):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
        return process.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
