"""Stage the optional private endpoint in a fresh, offline Q4 worker release."""

from pathlib import Path
import shutil
import sys


def install(serve, reader):
    here = Path(__file__).resolve().parent
    dest = serve / "checkpoint_sharing"
    src = serve / "server.py"
    text = src.read_text()
    marker = '            if self.path == "/internal/pcc-cache":'
    if text.count(marker) != 1 or "pcc-prefix" in text or dest.exists():
        raise ValueError("Expected an unmodified metered Q4 worker with chat cache")
    dest.mkdir(mode=0o700)
    (dest / "__init__.py").touch()
    for file in ("gpu_side.py", "ranges.py", "stream_state.py"):
        shutil.copyfile(here / file, dest / file)
    for file in ("pcc_service.py", "managed.py"):
        shutil.copyfile(reader / file, dest / file)
    shutil.copyfile(here.parent / "worker_meter.py", serve / "worker_meter.py")
    hook = """            if self.path in ("/internal/pcc-prefix", "/internal/pcc-prefix/export"):
                from serve.checkpoint_sharing import gpu_side
                return gpu_side.handle(self, svc)
"""
    src.write_text(text.replace(marker, hook + marker))


if __name__ == "__main__":
    install(*map(Path, sys.argv[1:]))
