import pytest

from roofline.head_report import BYTES, report


def test_decode_pooling_and_coverage():
    data = {
        "profile": "0" * 64,
        "measurements": [
            {
                "format": kind,
                "prompt": i,
                "rep": rep,
                "windows": 64,
                "n": 192,
                "decode": 1 + i % 2,
                "free": 42,
            }
            for kind in BYTES
            for rep in range(1, 6)
            for i in range(6)
        ],
        "resources": {
            k: {"bytes": b, "extra_weight_bytes": 0 if k == "bf16" else b}
            for k, b in BYTES.items()
        },
    }
    result = report(data)
    assert result["int8"]["median_tokens_per_second"] == 128
    assert result["int8"]["extra_MiB"] == 769
    assert result["q8_block"]["tokens_per_window"] == 3
    rows = data["measurements"]
    last = rows.pop()
    with pytest.raises(ValueError, match="incomplete"):
        report(data)
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        report(data)
    rows[-1] = {**last, "n": 1}
    with pytest.raises(ValueError, match="timing"):
        report(data)
    rows[-1] = last
    data["resources"]["mxfp8"]["bytes"] -= 1
    with pytest.raises(ValueError, match="accounting"):
        report(data)
