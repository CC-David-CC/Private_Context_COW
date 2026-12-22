import pytest

from roofline.scale_report import SHAPES, TILES, report


def test_matched_scale_search():
    samples = [
        {
            "shape": shape,
            "count": count,
            "rows": rows,
            "variants": [
                {"scale_bits": b, "bn": n, "warps": w, "us": [float(b)] * 8}
                for b in (8, 32)
                for n, w in TILES
            ],
        }
        for shape, count in SHAPES.items()
        for rows in (1, 4)
    ]
    fixture = {
        "counts": {"total_scales": 38535168, "decode_scales": 37748736},
        "samples": samples,
    }
    assert report(fixture)[1] == [2560.0, 640.0, 640.0]
    last = samples.pop()
    with pytest.raises(ValueError, match="missing"):
        report(fixture)
    samples.append(last)
    last["variants"][0] = last["variants"][1]
    with pytest.raises(ValueError, match="repeated"):
        report(fixture)
