import pytest

from roofline.resume_report import table


def example(n=50000):
    cases = []
    for prefix in (n, n - 26):
        rows = []
        for _ in range(3):
            for kind in ("resident", "file", "fresh"):
                cached = 0 if kind == "fresh" else prefix
                rows.append(
                    {
                        "arm": kind,
                        "cached_tokens": cached,
                        "reread_tokens": prefix - cached,
                        "appended_tokens": n - prefix,
                        "outputs": 192,
                        "forwards": n - cached + 260,
                        "windows": 100,
                        "first_s": 0.4,
                        "last_s": 1.95,
                        "done_s": 2.0,
                        "generation_s": 1.6,
                        "create_s": 0.25 if kind == "fresh" else None,
                        "deserialize_s": 0.12 if kind == "file" else None,
                        "load_bytes": 1024 if kind == "file" else None,
                        "free_bytes": 12 * 2**30,
                    }
                )
        cases.append(
            {
                "prefix": prefix,
                "save_s": 0.5,
                "state_bytes": 1024 + 262144 * 4,
                "samples": rows,
            }
        )
    return {"profile": "a" * 64, "cases": cases}


def test_decode_and_total_have_separate_clocks():
    text = table(example())
    assert text.count("120.00") == text.count("96.00") == 6
    assert "| 26 | Checkpoint file |" in text


@pytest.mark.parametrize(
    "row,key,value",
    [
        (0, "reread_tokens", 50000),
        (0, "forwards", 50260),
        (1, "load_bytes", None),
        (1, "deserialize_s", 0.9),
        (2, "create_s", None),
        (1, "generation_s", float("nan")),
        (1, "windows", 92),
        (2, "last_s", 2.1),
        (0, "appended_tokens", 0),
        (0, "arm", "unknown"),
    ],
)
def test_bad_resume_observations(row, key, value):
    data = example()
    data["cases"][1]["samples"][row][key] = value
    with pytest.raises(ValueError):
        table(data)


def test_long_prefix():
    data = example(131072)
    with pytest.raises(ValueError, match="prefixes"):
        table(data)
    data["positions"] = 131072
    assert "Resident snapshot" in table(data)


def test_missing_resume_pairs():
    data = example()
    data["cases"][0]["samples"].pop()
    with pytest.raises(ValueError):
        table(data)
