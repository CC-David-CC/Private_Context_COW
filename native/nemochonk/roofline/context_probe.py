"""Deterministic, local retrieval check with known token offsets."""

import random
import re

LABELS = ("Atlas", "Bramble", "Cobalt")
ANSWERS = ("739152", "426891", "850347")
INTRO = (
    "There are three registry entries among ordinary field notes. "
    "Keep their six-digit codes for the final question.\n"
)
QUERY = (
    "\nWhat are the registry codes for Atlas, Bramble and Cobalt, in that order? "
    "Copy only the three six-digit codes, separated by spaces."
)


def make_ids(encode, head, tail, length):
    """Insert whole, text-only entries after applying the model's chat template."""
    if length < 4096:
        raise ValueError("probe needs at least 4096 positions")
    rng = random.Random(712405)
    out = list(head)
    offsets = (length // 20, length // 2, length * 19 // 20)
    lines = [
        encode(
            f"Field note {i}. The {color} {bird} was seen near the {place} in {month}.\n"
        )
        for i in range(1056)
        for color, bird, place, month in [
            (
                rng.choice(["gray", "white", "brown", "blue", "red"]),
                rng.choice(["heron", "crane", "sparrow", "pigeon", "duck"]),
                rng.choice(["marsh", "oak", "farm", "river", "pier"]),
                rng.choice(["May", "April", "July", "September", "March"]),
            )
        ]
    ]

    def fill(stop):
        if len(out) > stop:
            raise ValueError("overlapping probe fields")
        while len(out) < stop:
            out.extend(rng.choice(lines)[: stop - len(out)])

    for position, name, code in zip(offsets, LABELS, ANSWERS, strict=True):
        fill(position)
        out.extend(
            encode(f"\nREGISTRY ENTRY. The registry code for {name} is {code}.\n")
        )
    fill(length - len(tail))
    return out + list(tail), offsets


def score(text):
    codes = re.findall(r"(?<!\d)\d{6}(?!\d)", text)
    return {
        "in_order": codes == list(ANSWERS),
        "present": [c in codes for c in ANSWERS],
    }
