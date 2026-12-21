# Smaller draft, full Exact verification

The first 65,536 rows of the INT8 proposal head gave **178.85 tokens/s** against 172.55 for the full 262,144 rows in a paired screen. Reusing recent text brought the smaller draft to 179.41. The simpler 65,536-row draft captured most of the improvement and needs no extra history or branch logic.

One RTX PRO 6000 Blackwell, 400,000 token capacity, single greedy sequence. [Paired timing and acceptance data](short272.json) · [Source](../qualify_shortlist.py) · [How to qualify](QUALIFICATION.md#smaller-proposal-vocabulary)

| Draft rows | Use recent text | Median tokens/s | Kept draft tokens / proposed | Verification windows per trial |
|---:|:---:|---:|---:|---:|
| 262,144 | No | 172.547 | 586 / 1,032 | 566 |
| 131,072 | No | 178.715 | 584 / 1,028 | 568 |
| 65,536 | No | 178.849 | 571 / 1,032 | 581 |
| 32,768 | No | 173.347 | 544 / 1,050 | 608 |
| 262,144 | Yes | 174.204 | 549 / 962 | 562 |
| 65,536 | Yes | 179.414 | 533 / 961 | 578 |

The first token of every window is known from the target. Draft counts exclude those known tokens and the separate history guesses. History uses the earlier [trigram lookup experiment](MATH.md#alternative-proposals-with-the-exact-target) within one request. The 65,536-row combination used 30 matching histories per trial, accepting 70 tokens on the first paths. One extra verification of a sibling produced no additional hit. The history variants remain offline experiments.

The target scores the **entire** vocabulary. A token outside the draft subset can still be emitted by the target. The subset is a direct view into the leading rows, without a mapping or per-request prompt inspection. The original INT8 entry holds 769 MiB of weights. The short draft reads 192.25 MiB of that per accelerated proposal with no reduction in allocated weight storage. Shrinking further saved reads but led to more rejections. None of these experiments changed the original four-bit routed experts.

In one pass through the six questions, **80 of the 1,152 reference tokens were outside the 65,536-row subset**. The counts were 18, 22, 1, 20, 5 and 14 respectively. Those tokens still appeared in the right positions because the target retained its full range.

All 180 timed responses and final states matched reference tokens, live caches, hidden endpoints and final logits. Each used 192 output tokens. Each timed trial pools six prompts, rotating the first variant by prompt and trial and reversing the order on alternating trials. There was one warmup round and five timed rounds. The comparison covers a small selection of prompts. The two leading fixed widths are close, and different languages or code vocabularies can change how often the draft guesses correctly. Input lengths and tasks follow [the original timing procedure](MATH.md#evidence-and-limits).

## Qualification of the 65,536-row run

The [independent run](math277.json) with the [published INT8 file](https://huggingface.co/davidflanagancomm/NemoChonk-Nano-95B-A7B-Preview-int8-reconstruction/tree/501c16d85989c65290ac412263384a9a7048ecbc) reached a median **178.86 tokens/s**, a 25.3% gain over the installed reconstruction reference at 142.73. Its five trials ranged from 178.72 to 178.87. Ordinary target decoding measured 108.18 tokens/s. Assisted feed throughput was 6,696 tokens/s on this panel, which mixes short and long inputs. Minimum sampled free memory was 27.875 GiB.

In this report the `exact_draft8` entry means the smaller draft. Its execution fingerprint is `a705b129e5c9247a4faf1c0d79d8c608ca2a80ce2633bcada64d09a21d6d4a28`. The [full-row report](math267.json) uses a separate fingerprint. Neither receipt can substitute for the other.

All 36 × 160 common-prefix choices and full logit digests matched the reconstruction reference. So did routing, four rollback boundaries, save and restore, interruption, schema, grammar, image and capacity tests through 400,000 tokens. The comparison is scoped to the measured inputs at matching feed boundaries. The faster history variant has only the short paired screen and remains unavailable as a serving option.

The isolated PCC backend matched the original private record byte for byte for both input schedules. Abort after one delivered token, retry, save at five, evict and resume for eleven all passed. The two input schedules can produce different answers on both builds. See the [schedule comparison](MATH.md#where-the-exact-guarantee-stops).

## Reproduce the screen

Start with the full prepacked INT8 draft environment and its matching reference and qualification. Use the same dedicated test GPU. Never serve an experimental graph under an existing profile. The probe uses private, disposable sessions and creates no persistent state.

```bash
export PCC_NANO_MATH=exact PCC_NANO_DRAFT_HEAD=int8 PCC_NANO_MIN_TOP1=100
export PCC_NANO_QUALIFICATION="$OUT/bundled/qualification.json"
export PCC_NANO_INT8_RECONSTRUCTION="$FILE"
python -Bu qualify_shortlist.py "$MODEL" "$OUT/base" "$OUT/shortlist.json"
python -B roofline/prop_report.py --shortlist "$OUT/shortlist.json"
python -B roofline/prop_report.py --shortlist roofline/short272.json
python -B - "$OUT/base/evidence.json" <<'PY'
import json, sys
with open(sys.argv[1]) as source:
    evidence = json.load(source)
print([sum(t >= 65536 for t in evidence[f"panel-mtp-{i}"][0]) for i in range(6)])
PY
```
