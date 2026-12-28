# Frozen-prefix decoding on a GeForce GTX 1080 Ti

Reproducibility supplement for Section 5 of the cache paper · 26 December 2026

**A smaller read can still cost more memory.** The packed representation reduced frozen bytes per head by about 18.7% relative to plain FP16, including metadata. Under the chosen fallback policy, every original FP32 prefix also stayed resident. The packed policy used about 2.81 times the frozen storage of FP16 once this copy was charged. Its device latency was slightly higher in both models. These runs provide a local accuracy check and a measurement of costs. They do not establish a deployment advantage.

[Protocol written before this run](Protocol.md) · [Input fingerprints](input-index.json) · [Summary](summary.json) · [8M records](resident-stories-8M.jsonl) · [28M records](resident-stories-28M.jsonl) · [8M audit](audit-stories-8M.json) · [28M audit](audit-stories-28M.json)

The dated protocol records the plan before data collection. Its reference to the earlier paper identifies the inputs listed in the single-call supplement.

## Questions and results

For each of two models, six public books provide four disjoint passage starts per book. This gives 48 model and passage combinations. Each has a common FP32 prefill of 128 tokens and two distinct experiments of 24 positions. With the next source tokens supplied to all policies, compare predictions after each input. With greedy feedback, start with a common prefill choice and compare the next 24 decisions. The later queries and states are particular to each policy. The single-call study uses the same books at different offsets. There is no claim of 48 independent models or books.

| Policy | Top choices matching FP32 on supplied histories, out of 1,152 | Complete greedy matches out of 48 | Device ms for 24 greedy steps, 8M | Device ms, 28M |
|---|---:|---:|---:|---:|
| FP32 | 1,152 | 48 | 21.66 | 36.91 |
| Plain FP16 | 1,152 | 48 | 21.73 | 36.92 |
| Plain affine byte | 1,143 | 43 | 21.74 | 37.06 |
| Guarded FP16 | 1,152 | 48 | 21.74 | 36.97 |
| Guarded affine byte | 1,152 | 48 | 21.76 | 37.00 |
| Guarded 16-bit keys and 9-bit values | 1,149 | 45 | 21.81 | 37.01 |

The two plain formats have no admission requirement. The guarded byte policy read the original FP32 head every time. Guarded FP16 passed 12,315 of 147,456 head reads under supplied histories. Packed passed 147,455 and needed one fallback. Under greedy feedback packed needed four fallbacks. The radius test is sufficient. A failed check does not establish a violation.

Two of the three divergent greedy continuations were on the 28M model. **Every packed read on that model passed the guard.** A bound on the real output for the same local inputs leaves the margin between the two largest final logits uncontrolled. Free-running paths can also encounter different inputs at later layers and steps. Conversely, FP16 matched every recorded top choice even though the sufficient FP16 test frequently rejected. Matching FP32 is not a test of factual accuracy.

| Frozen storage per head | Width 16 | Width 32 |
|---|---:|---:|
| Plain FP16 | 8,192 B | 16,384 B |
| Packed and metadata | 6,660 B | 13,316 B |
| Resident recovery copy | 16,384 B | 32,768 B |
| Packed plus recovery | 23,044 B | 46,084 B |
| Common live buffer, additional | 4,096 B | 8,192 B |

Each head uses 128 rows of keys and values, 16 bytes per channel for the four affine parameters and one four-byte radius. The live buffer reserves 32 rows at FP32. The table describes individual policy data. The harness allocates reusable buffers for several policies. Logical reads charge the threshold and the selected branch of the head on every decision. They do not measure DRAM transactions, peak memory or the cost of obtaining a copy from another device.

## What was timed

The six policies ran in a seeded random order on each passage after warm-up, three rounds for each condition. Device events enclose the 24 CUDA graph launches. These include projections, layer normalization, attention, fallback reads, feed-forward operations, logits and greedy choice. They exclude tokenization, common prefill, graph capture, prefix preparation, host transfers and evaluation. Per record use the middle of three device times, then take the median across 24 records per model. The paired ratio uses each record's FP16 baseline first, so it differs from dividing table entries.

Packed to plain FP16 ratios had medians 1.00655 and 1.00334. The respective interquartile ranges were 1.0011–1.0110 and 1.0004–1.0058. Median host preparation including transfers was 12.04 versus 3.00 ms on 8M and 17.05 versus 5.68 ms on 28M. The computer was shared. Six books, short contexts, a custom implementation and one older GPU preclude a broad speed ranking. Plain FP16 is a particularly important control in this run.

In the [isolated kernel pilot](earlier-kernel.json) an artificial throughput workload of 512 heads gave 81.82 microseconds for the guarded kernel and 61.11 for FP16, about 34% slower. That pilot isolated attention and used a different workload. Its timing should not be pooled with the full decode results.

## Checks and replay

- The published model identifiers, revisions, book identifiers, file sizes and SHA-256 values are in the [input index](input-index.json). No weights, text, token sequences or generated continuations are distributed here. Raw records include counts, logit digests, aggregate errors, offsets and repeated times.
- The device ran the [CUDA source](steps.cu) through [the driver wrapper](pathgpu.py) on a GTX 1080 Ti with driver 582.78, using the [NVRTC 12.6.85 package](https://pypi.org/project/nvidia-cuda-nvrtc-cu12/12.6.85/) and compute_61 PTX. A fresh CPU full-prefix recomputation on one supplied-history endpoint per book per model had maximum absolute difference 0.000025273 or less from the FP32 device logits. The first and third repetitions agreed bit for bit on stored device logit digests and acceptance counts for every cell. The middle repetitions supplied timings.
- [The exact audit](checks.py) rebuilds the frozen arrays and header, verifies the fused decode rounding intervals and high bits, and checks the inequality in §5 with exact integers and rational arithmetic for each of 6,144 distinct head blocks in each guarded format. It uses the actual width of 16 or 32. The quick floating-point diagnostic named bound in the original raw log uses 16 operations at both widths. It is retained for reproducibility and **is not the certificate**. The exact acceptance check for width 32 uses all 32 operations. The local claim concerns real softmax on the specified rounded rows. Machine-level softmax accumulation and complete model execution are outside that guarantee.
- To regenerate summary.json run `python -B report.py` beside both JSONL files in a working copy. It needs only Python and NumPy. To audit inputs and guards use Windows Python 3.12.10, NumPy 2.2.6 and `regex==2023.10.3` (module version 2.5.135) with assertions enabled. Set the environment variable ATTENTION_INPUTS to the directory containing the paths in [the input index](input-index.json), and ATTENTION_NVRTC to the directory containing nvrtc64_120_0.dll and nvrtc-builtins64_126.dll. Otherwise the scripts look in the inputs and nvrtc subdirectories respectively. Use the NVIDIA driver and CUDA tooling described above. The exact host audit imports the driver wrapper but launches no benchmark. The recorded metadata contains hashes and measurements. Obtain the models and books separately under their applicable terms.
- With the recorded JSONL files in place, run `python -B checks.py stories-8M` and `python -B checks.py stories-28M`. To generate new timing files use a separate clean copy of the scripts, source and input index with no JSONL output yet. Run `python -B bench.py stories-8M` and `python -B bench.py stories-28M`, then the audit and report steps. The benchmark refuses to overwrite records. Timing will vary.

## Most informative next experiment

Choose a backup policy and freeze it before collecting new data. Compare packed and FP16 at a matched service specification, with any abstention recorded. Include backup and live storage, transfers, end-to-end elapsed time, preparation, first-token delay, sustained throughput and latency tails. Preserve raw speed baselines. Add a longer-context model from a different family with a competitive fused implementation. For downstream claims, measure loss and a task metric along with agreement. This would test whether a locally certified read is worth its total cost.
