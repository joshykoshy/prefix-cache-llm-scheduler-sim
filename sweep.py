"""Run the full ablation: `python sweep.py`  -> results/results.csv, results/table.md, results/*.png"""
import csv, itertools, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from kvsim.sim import Sim
from kvsim.workload import make_workload

CAPS = [1500, 3000, 6000, 12000, 40000]   # KV blocks of 16 tokens
POLICIES = ["lru", "lfu", "cost"]
SCHEDS = ["fcfs", "sjf", "lpm"]
RATES = {"busy": 9.0, "overload": 40.0}    # requests/s
SEEDS = [1, 2, 3]
SHARES = [0.1, 0.5, 0.9]
OUT = "results"


def run(job):
    seed, rate_name, share, cap, pol, sched = job
    m = Sim(make_workload(seed, rate=RATES[rate_name], share=share), cap, pol, sched).run()
    return dict(seed=seed, load=rate_name, share=share, cap=cap, policy=pol, sched=sched, **m)


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(s, r, 0.9, c, p, k) for s, r, c, p, k in itertools.product(SEEDS, RATES, CAPS, POLICIES, SCHEDS)]
    # sharing ablation at a constrained cache: baseline vs cache-aware
    jobs += [(s, r, sh, 3000, p, k) for s, r, sh in itertools.product(SEEDS, RATES, [0.1, 0.5]) for p, k in [("lru", "fcfs"), ("cost", "lpm")]]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run, jobs, chunksize=4))
    with open(f"{OUT}/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    report(rows)


def avg(rows, **flt):
    sel = [r for r in rows if all(r[k] == v for k, v in flt.items())]
    return {m: float(np.mean([r[m] for r in sel])) for m in ("hit_rate", "ttft_p50", "ttft_p99", "throughput", "preemptions")}


def report(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = ["# Results (mean of seeds %s)\n" % SEEDS]
    L.append("## Baseline vs cache-aware, share=0.9\n")
    L.append("| load | cache (blocks) | FCFS+LRU p99 TTFT (s) | LPM+best p99 TTFT (s) | FCFS+LRU tok/s | LPM+best tok/s | best policy | hit FCFS+LRU | hit LPM+best |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for load in RATES:
        for cap in CAPS:
            base = avg(rows, load=load, cap=cap, share=0.9, policy="lru", sched="fcfs")
            best = min(POLICIES, key=lambda p: avg(rows, load=load, cap=cap, share=0.9, policy=p, sched="lpm")["ttft_p99"])
            a = avg(rows, load=load, cap=cap, share=0.9, policy=best, sched="lpm")
            L.append(f"| {load} | {cap} | {base['ttft_p99']:.1f} | {a['ttft_p99']:.1f} ({100*(a['ttft_p99']/base['ttft_p99']-1):+.0f}%) | {base['throughput']:.0f} | {a['throughput']:.0f} ({100*(a['throughput']/base['throughput']-1):+.0f}%) | {best} | {base['hit_rate']:.2f} | {a['hit_rate']:.2f} |")
    L.append("\n## Where the advantage shrinks: low prefix sharing (cache = 3000 blocks)\n")
    L.append("| load | share | FCFS+LRU p99 (s) | LPM+cost p99 (s) | FCFS+LRU tok/s | LPM+cost tok/s | hit FCFS+LRU | hit LPM+cost |")
    L.append("|---|---|---|---|---|---|---|---|")
    for load in RATES:
        for sh in [0.1, 0.5, 0.9]:
            b = avg(rows, load=load, cap=3000, share=sh, policy="lru", sched="fcfs")
            a = avg(rows, load=load, cap=3000, share=sh, policy="cost", sched="lpm")
            L.append(f"| {load} | {sh} | {b['ttft_p99']:.1f} | {a['ttft_p99']:.1f} | {b['throughput']:.0f} | {a['throughput']:.0f} | {b['hit_rate']:.2f} | {a['hit_rate']:.2f} |")
    L.append("\n## Full grid (share=0.9, overload): p99 TTFT s / tok/s / hit rate\n")
    L.append("| cache | " + " | ".join(f"{k}+{p}" for k in SCHEDS for p in POLICIES) + " |")
    L.append("|---|" + "---|" * (len(SCHEDS) * len(POLICIES)))
    for cap in CAPS:
        cells = []
        for k in SCHEDS:
            for p in POLICIES:
                a = avg(rows, load="overload", cap=cap, share=0.9, policy=p, sched=k)
                cells.append(f"{a['ttft_p99']:.0f} / {a['throughput']:.0f} / {a['hit_rate']:.2f}")
        L.append(f"| {cap} | " + " | ".join(cells) + " |")
    open(f"{OUT}/table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    colors = {"fcfs": "#555555", "sjf": "#c08a2e", "lpm": "#1f6f8b"}
    for metric, load, name, yl in [("ttft_p99", "busy", "p99_ttft_busy", "p99 TTFT (s), busy load"),
                                   ("throughput", "overload", "throughput_overload", "throughput (tok/s), overload"),
                                   ("hit_rate", "overload", "hit_rate", "prefix hit rate (tokens)")]:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for k in SCHEDS:
            for p, ls in zip(POLICIES, ["-", "--", ":"]):
                ax.plot(CAPS, [avg(rows, load=load, cap=c, share=0.9, policy=p, sched=k)[metric] for c in CAPS],
                        ls, color=colors[k], marker="o", ms=3, label=f"{k}+{p}")
        ax.set_xscale("log"); ax.set_xlabel("KV cache size (16-token blocks)"); ax.set_ylabel(yl)
        ax.grid(alpha=.3); ax.legend(fontsize=6, ncol=3)
        fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
