"""Private subprocess protocol for one isolated worker."""

import contextlib
import subprocess


@contextlib.contextmanager
def engine(args):
    if "--serve" not in args:
        raise ValueError("Pass an isolated two-pass worker command with --serve")
    with subprocess.Popen(args, stdin=-1, stdout=-1, text=True) as p:

        def call(command, tag):
            if command:
                print(command, file=p.stdin, flush=True)
            result = []
            for line in p.stdout:
                if line.startswith(("ERR", "SERR", "FATAL")):
                    raise ValueError(line.strip())
                if line.startswith("T "):
                    result.append(int(line.split()[1]))
                if line.startswith(tag):
                    print(line.strip(), flush=True)
                    return result, line.split()
            raise RuntimeError("Engine exited")

        try:
            call(None, "READY ")
            yield call
        finally:
            p.stdin.close()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
