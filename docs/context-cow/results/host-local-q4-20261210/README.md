# Same-host Qwen4 Q4 continuation on CPU and CUDA

On December 10, 2026, two isolated llama.cpp workers on llm-60 exchanged a local slot in each direction. Both used the same binary, Q4 model, BF16 engram, one pass, Q8 KV, 16,384 context, thinking off and MTP off. The CUDA worker held 23,792 MiB on the RTX PRO 6000. The CPU process held zero GPU memory. The question asked for an independently counted value in a frozen log, with greedy generation.

| Writer → reader | Tokens used from file | Input evaluated | Answer | Restore time |
|---|---:|---:|---:|---:|
| GPU → CPU | 5,591 | 41 | 286 | 48.794 ms |
| CPU → GPU | 5,591 | 41 | 286 | 56.919 ms |
| CPU cold control | 0 | 5,632 | 286 | — |
| GPU cold control | 0 | 5,632 | 286 | — |

Each checkpoint contained 274,806,896 bytes. Stop the writer, start the reader with the matching profile, restore the file, and check both the load receipt and the subsequent generation's actually reused tokens. Run a separate cold control with identical input on each reader. Use local trusted test data and worker-private slot directories.

A separate control tried reading a native Strata checkpoint from the deployed two-pass GPU profile with the llama.cpp CPU reader. That reader returned HTTP 400. Routing a production side question between these profiles requires replay of the saved conversation until an engine implements and qualifies a compatible continuation. The two positive transfers above exercised the engine directly. Public QCodex routing is a separate qualification.

The binary hash, input hash, per-run counters, timings and accepted token IDs are in [the measurements](measurements.json). The tested source is [the llama.cpp fork at bac5226](https://github.com/CC-David-CC/llama.cpp/commit/bac522662109109bd2a267b77832c1e6043f4e17).
