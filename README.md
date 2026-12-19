# Prefix-cache-aware LLM scheduler simulator

From-scratch discrete-event simulator of one continuous-batching GPU worker with a radix-tree KV prefix cache (block granularity, refcount pinning, LRU / LFU / cost-benefit eviction) and three schedulers: FCFS, shortest-job-first, and cache-aware longest-prefix-match (LPM) with aging. No GPU, no APIs.

**Complexity:** complex. A refcounted radix-tree KV cache inside a memory-constrained discrete-event simulator (with preemption), a multi-factor ablation of schedulers and eviction policies, measured results over seeded runs, and a tested invariant suite.

## What it shows
Core ideas behind prefix caching and cache-aware scheduling in LLM serving (as in vLLM and SGLang), in about 400 lines of Python. Headline: LPM scheduling cuts p99 TTFT by up to 30% and lifts throughput by up to 15% when the cache is small, and gives nothing (or slightly hurts p99) when the cache is large or prefix sharing is low.

## Run
```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux/macOS: .venv/bin/python
.venv/Scripts/python -m pytest -q                            # 10 tests, ~3 s
.venv/Scripts/python sweep.py                                # full sweep, ~30 s, deterministic
```
Outputs in `results/`: `results.csv` (every run), `table.md`, `p99_ttft_busy.png`, `throughput_overload.png`, `hit_rate.png`.

## Layout
- `kvsim/radix.py` radix tree: `match` (read-only), `pin`, `insert`, `release`, `evict` (unpinned leaves only), policies.
- `kvsim/workload.py` shared system prompts (35%), multi-turn chats (35%), few-shot templates (30%); Zipf(1.1) prefix popularity over 80 system prompts and 30 templates; Poisson arrivals; `share` = fraction of requests that reuse a shared prefix (the rest are unique).
- `kvsim/sim.py` event heap (arrivals, steps), admission, preemption, cost model, metrics.
- `sweep.py`, `tests/test_kvsim.py`.

## Cost model (derivation)
One iteration = admit new requests (prefill their uncached tokens) + one decode step for every running request.
- Prefill is compute-bound: about 14 GFLOP per token for a 7B model, at roughly 200 TFLOP/s effective that is about 0.06 ms per uncached token. `PREFILL_MS_PER_TOK = 0.06`. Cached prefix tokens cost nothing.
- Decode is memory-bound: each step reads all weights once (14 GB at about 2 TB/s = 7 ms) plus the KV of every running request (about 0.5 MB per token, which is 0.00025 ms per context token). `step = 7 + 0.00025 * sum(context)` ms.
- Batch cap 32. KV memory budget in 16-token blocks covers cached tree nodes plus private blocks (prompt tail and generated tokens). When a decode step needs a block and nothing is evictable, the most recently admitted request is preempted and recomputed (its prefix is usually still cached).
- TTFT = end of the iteration that admits the request, minus arrival. Constants are plausible, not measured on hardware; relative results matter, absolute seconds do not.

## Results (3 seeds, 1500 requests each; `results/table.md` has everything)
Loads: "busy" = 9 req/s (queueing builds up), "overload" = 40 req/s (throughput is service-bound). Throughput is only meaningful under overload, because at lower load it is limited by arrivals.

| load | cache (blocks) | FCFS+LRU p99 TTFT (s) | LPM+best p99 TTFT (s) | FCFS+LRU tok/s | LPM+best tok/s |
|---|---|---|---|---|---|
| busy | 1500 | 53.9 | 37.8 (-30%) | | |
| busy | 3000 | 32.4 | 29.8 (-8%) | | |
| busy | 12000 | 15.8 | 18.6 (+17%) | | |
| busy | 40000 | 14.7 | 17.7 (+21%) | | |
| overload | 1500 | 102.6 | 84.2 (-18%) | 1078 | 1237 (+15%) |
| overload | 3000 | 81.5 | 77.7 (-5%) | 1265 | 1327 (+5%) |
| overload | 40000 | 64.1 | 66.3 (+3%) | 1443 | 1443 (0%) |

Findings:
- At constrained cache sizes (1500 to 3000 blocks) LPM raises the hit rate (0.40 to 0.55 at 1500) and beats FCFS+LRU on both p99 TTFT and throughput.
- The advantage disappears as the cache grows: from about 6000 blocks the throughput gain is about 1% or less, and at 12000 blocks and above LPM's p99 is slightly worse, because reordering delays unlucky requests (aging bounds this, it does not remove it).
- With low sharing (share 0.1) the gain is about 1% (hit rate 0.06 vs 0.07).
- Almost all of the gain comes from the scheduler. LRU, LFU and cost-benefit eviction differ by 0 to 2% in this workload; I do not claim an eviction-policy winner. The "best policy" column just picks the lowest p99 of three near-equal values.
- SJF (an oracle that knows output length) gives a very low median TTFT but the worst p99 (starvation), so it loses on the tail.

![p99](results/p99_ttft_busy.png) ![tput](results/throughput_overload.png) ![hit](results/hit_rate.png)

## Verification
Tests: pinned nodes are never evicted (randomised op sequence, all policies), refcount equals number of holders, `size` equals a tree walk, only unpinned leaves are evicted, every request completes with exactly `out_len` tokens, memory never exceeds capacity, all pins and private blocks are released at the end, preemption path is exercised (tiny cache), identical metrics for identical seeds.

## Limits
- Single worker, no tensor parallelism, no chunked prefill, no speculative decoding. Prefill cost ignores attention over the cached prefix.
- Synthetic workloads and a hand-derived cost model, not calibrated to a real GPU or trace. Chat turns arrive open-loop (the next turn does not wait for the previous reply) and generated tokens are not inserted into the cache.
- The tree is a block-level trie, not a path-compressed radix tree; same behaviour, more nodes.
- LPM looks only at the 64 oldest waiting requests (bounds cost). The oracle SJF knows output lengths. Hit rate counts first admission only. 3 seeds, no confidence intervals; small differences (about 2% or less) are noise.

## Extend
1. Calibrate the cost model against a real vLLM/SGLang run (or a public trace) and add chunked prefill.
2. Closed-loop chat (next turn arrives after the reply plus think time) and caching generated tokens, then compare eviction policies where reuse is on recent history.
3. Multi-worker with cache-aware routing (route to the replica holding the longest prefix) and a load-balance penalty.
