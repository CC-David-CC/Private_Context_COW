"""Prepare controlled visual prompts or check their decoded answers."""

import argparse
import json
import re
from pathlib import Path

from chat import Response
from vision_prompt import prepare


def fixtures(root, folder):
    from PIL import Image, ImageDraw

    folder.mkdir(mode=0o700)

    def encode(name, images, question):
        ids = prepare(
            root,
            [folder / f"{i}.png" for i in images],
            question,
            "low",
            folder / f"{name}.npz",
        )
        (folder / f"{name}.json").write_text(json.dumps(ids))
        return ids

    same = []
    for color in ("red", "blue", "green"):
        image = Image.new("RGB", (336, 224), color)
        image.save(folder / f"{color}.png")
        same.append(
            encode(
                color,
                [color],
                "What is the single dominant color in this picture? Answer with just one color word.",
            )
        )
    if not same[0] == same[1] == same[2]:
        raise AssertionError("color control requires identical input tokens")
    image = Image.new("RGB", (560, 420), "white")
    draw = ImageDraw.Draw(image)
    for left in (70, 235, 400):
        draw.ellipse([left, 150, left + 90, 240], fill="blue")
    image.save(folder / "circles.png")
    encode(
        "circles",
        ["circles"],
        "How many blue circles are in the picture? Answer with a single digit.",
    )
    encode(
        "pair",
        ["red", "blue"],
        "Which color comes first and which comes second? Respond with the two color names only.",
    )


def check(root, path):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tokenizer = MistralTokenizer.from_file(str(root / "tekken.json"))
    expected = {
        "red": ["red"],
        "green": ["green"],
        "blue": ["blue"],
        "pair": ["red", "blue"],
        "circles": ["3"],
    }
    for line in path.read_text().splitlines():
        row = json.loads(line)
        name = Path(row["prompt"]).stem
        parser = Response(
            tokenizer.instruct_tokenizer.tokenizer.id_to_byte_piece, set()
        )
        answer = "".join(parser.add(token) for token in row["tokens"])
        print(name, len(row["tokens"]), answer)
        if parser.mode != "done" or re.findall(
            r"[a-z0-9]+", answer.lower()
        ) != expected.pop(name):
            raise AssertionError((name, parser.mode, answer))
    if expected:
        raise AssertionError(list(expected))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path, help="new directory or JSONL output to check")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    (check if args.check else fixtures)(args.root, args.path)
