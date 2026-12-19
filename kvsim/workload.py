"""Synthetic workloads: shared system prompts, multi-turn chats, few-shot templates.
Zipf prefix popularity, Poisson arrivals. `share` = fraction of requests that reuse shared prefixes."""
from dataclasses import dataclass, field
import numpy as np

B = 16  # tokens per KV block


@dataclass
class Request:
    id: int
    arrival: float
    blocks: list          # full prompt blocks (tuples of B token ids), cacheable
    tail: int             # leftover prompt tokens (< B), private
    out_len: int
    prompt_len: int = 0
    # runtime state
    path: list = field(default_factory=list)
    gen: int = 0
    priv: int = 0
    first_admit: float = -1.0
    ttft: float = -1.0
    finish: float = -1.0
    cached_tokens: int = 0   # prefix hit at first admission (for hit rate)
    hit_now: int = 0
    preempts: int = 0


def make_workload(seed, n=1500, rate=1.0, share=0.9, n_sys=80, n_fs=30, zipf=1.1):
    rng = np.random.default_rng(seed)
    ctr = [10_000_000]

    def fresh(k):
        ctr[0] += k
        return list(range(ctr[0] - k, ctr[0]))

    def zipf_pick(m):
        p = 1 / np.arange(1, m + 1) ** zipf
        return int(rng.choice(m, p=p / p.sum()))

    sys_p = [rng.integers(0, 50000, int(rng.integers(256, 1025))).tolist() for _ in range(n_sys)]
    fs_p = [rng.integers(0, 50000, int(rng.integers(1024, 2049))).tolist() for _ in range(n_fs)]
    raw = []  # (arrival, tokens, out_len)
    t = 0.0
    while len(raw) < n:
        t += rng.exponential(1 / rate)
        kind = rng.choice(["sys", "chat", "fs"], p=[0.35, 0.35, 0.3])
        shared = rng.random() < share
        user = lambda: fresh(int(rng.integers(30, 200)))
        if kind == "sys":
            toks = (sys_p[zipf_pick(n_sys)] if shared else fresh(int(rng.integers(256, 1025)))) + user()
            raw.append((t, toks, int(rng.integers(32, 257))))
        elif kind == "fs":
            toks = (fs_p[zipf_pick(n_fs)] if shared else fresh(int(rng.integers(1024, 2049)))) + user()
            raw.append((t, toks, int(rng.integers(16, 129))))
        else:
            hist = list(sys_p[zipf_pick(n_sys)]) if shared else fresh(int(rng.integers(256, 1025)))
            at = t
            for _ in range(int(rng.integers(2, 6)) if shared else 1):
                hist = hist + user()
                out = int(rng.integers(50, 201))
                raw.append((at, list(hist), out))
                hist = hist + fresh(out)  # assistant reply becomes history (open-loop: ponytail)
                at += rng.exponential(10.0)
    raw.sort(key=lambda r: r[0])
    reqs = []
    for i, (a, toks, o) in enumerate(raw[:n]):
        nb = len(toks) // B
        blocks = [tuple(toks[j * B:(j + 1) * B]) for j in range(nb)]
        reqs.append(Request(i, a, blocks, len(toks) - nb * B, o, prompt_len=len(toks)))
    return reqs
