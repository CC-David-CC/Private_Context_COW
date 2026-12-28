"""Apply the failure-atomic publication fix to the pinned Q4 header, outside its checkout."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


HEADER = Path("strata/core/conversation_cache.hpp")
ORIGINAL = "030ec9ca4b69e7f41eb86fd99801ec75b2ff18ebbfc2401c1a3d546cd108d68b"
BEFORE = b"""        entries_.push_back(std::move(image));
        serials_.push_back(next_serial_++);
        bytes_ += n;
"""
# The serial must roll back even when the deque allocates a new map or block.
# Keep the input available for a retry, as in Strata #9486 and put_exchanged.
AFTER = b"""        // Keep the serials and images paired even if allocation fails.
        serials_.push_back(next_serial_);
        try {
            entries_.push_back(std::move(image));
        } catch (...) {
            serials_.pop_back();
            throw;
        }
        ++next_serial_;
        bytes_ += n;
"""


def fixed(raw):
    if sha256(raw).hexdigest() != ORIGINAL or raw.count(BEFORE) != 1:
        raise ValueError("Unrecognized Strata conversation cache. Review the engine pin.")
    return raw.replace(BEFORE, AFTER, 1)


def prepare(includes, overlay):
    source = includes / HEADER
    target = overlay / HEADER
    if includes.resolve() in [target.resolve(), *target.resolve().parents]:
        raise ValueError("Use an out-of-source build")
    data = fixed(source.read_bytes())
    if target.is_file() and target.read_bytes() == data:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as private:
        private.write(data)
    Path(private.name).replace(target)
    if target.read_bytes() != data:
        raise OSError("Incomplete cache header")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("includes", type=Path)
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    print(prepare(args.includes, args.overlay))
