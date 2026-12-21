"""Check paired adaptive decode measurements and the projection microbenchmark."""
import json
import statistics
from pathlib import Path


def load(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


def paired(name, flag):
    rows = load(name)
    if len(rows) != 24:
        raise ValueError("partial panel")
    for i in range(6):
        items = [r for r in rows if r["prompt"] == i]
        order = [r[flag] for r in items]
        if sorted(order) != [False, False, True, True] or order != order[::-1]:
            raise ValueError("unmatched conditions")
        if len({(r["prefix"], tuple(r["windows"])) for r in items}) != 1:
            raise ValueError("mismatched inputs or window counts")
        if any(r["match"] is not True or r["tokens"] != 192 or
               r["width"] != "adaptive" or not 0 < r["seconds"] < 450 for r in items):
            raise ValueError("invalid observation")
    print(name, [round(2304 / sum(r["seconds"] for r in rows if r[flag] == b), 2)
                 for b in (False, True)])


if __name__ == "__main__":
    paired("cache239", "cache")
    paired("pair241", "tile")
    paired("tables242", "table")
    for row in load("layout240"):
        print(row["shape"], row["count"], [round(statistics.median(v), 3)
                                           for v in row["us"]])
    print("branch totals", list(map(sum, zip(*load("branch239"), strict=True))))
