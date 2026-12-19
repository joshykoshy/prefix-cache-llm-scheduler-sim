"""Discrete-event simulator of one continuous-batching GPU worker (iteration-level scheduling).

Cost model (7B-class model on a ~2 TB/s GPU; see README):
  prefill  : PREFILL_MS_PER_TOK * uncached prompt tokens          (compute-bound)
  decode   : DECODE_BASE_MS + DECODE_MS_PER_CTX_TOK * sum(ctx)    (memory-bound: weights + KV reads)
"""
import heapq
from collections import deque
from .radix import RadixCache
from .workload import B

PREFILL_MS_PER_TOK = 0.06
DECODE_BASE_MS = 7.0
DECODE_MS_PER_CTX_TOK = 0.00025
MAX_BATCH = 32
AGING_TOK_PER_S = 200.0  # LPM starvation guard: each second of waiting is worth 200 matched tokens


def _cdiv(a, b):
    return -(-a // b)


class Sim:
    def __init__(self, reqs, capacity_blocks, policy="lru", sched="fcfs"):
        self.reqs, self.cap, self.sched = reqs, capacity_blocks, sched
        self.cache = RadixCache(policy)
        self.waiting, self.running = [], []
        self.priv_total = 0
        self.tokens_out = 0
        self.preemptions = 0
        self.events = []  # heap of (time, seq, kind, payload)
        self.seq = 0
        self.busy = False
        self.now = 0.0
        self.max_used = 0
        for r in reqs:
            self.push(r.arrival, "arrive", r)

    def push(self, t, kind, payload=None):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, payload))

    def used(self):
        return self.cache.size + self.priv_total

    def run(self):
        while self.events:
            self.now, _, kind, r = heapq.heappop(self.events)
            if kind == "arrive":
                self.waiting.append(r)
                if self.busy:
                    continue
            self.step()
        return self.metrics()

    # ---- scheduling -------------------------------------------------
    def pick(self):
        w = self.waiting
        if self.sched == "fcfs":
            return min(w, key=lambda r: (r.arrival, r.id))
        if self.sched == "sjf":  # oracle: knows output length. ponytail: no aging, can starve long jobs
            return min(w, key=lambda r: (r.prompt_len + r.out_len, r.id))
        # lpm: longest cached prefix first, with aging. ponytail: scan only the 64 oldest to bound cost
        cand = sorted(w, key=lambda r: (r.arrival, r.id))[:64]
        return max(cand, key=lambda r: (len(self.cache.match(r.blocks)) * B + AGING_TOK_PER_S * (self.now - r.arrival), -r.id))

    def admit(self, r):
        """Try to admit r; returns False if memory can't fit (nothing changed)."""
        c = self.cache
        path = c.match(r.blocks)
        new_blocks = len(r.blocks) - len(path)
        priv = _cdiv(r.tail + 1, B)
        c.pin(path, self.now)  # pin matched prefix first so eviction can't take it
        need = new_blocks + priv - (self.cap - self.used())
        if need > 0:
            c.evict(need, self.now)
        if new_blocks + priv > self.cap - self.used():
            c.release(path, self.now)  # ponytail: hits already bumped; harmless
            return False
        for n in path:
            n.hits += 1
        r.path = path + c.insert(path, r.blocks[len(path):], self.now)
        r.priv = priv
        self.priv_total += priv
        if r.first_admit < 0:
            r.first_admit = self.now
            r.cached_tokens = len(path) * B
        r.gen, r.hit_now = 0, len(path) * B
        return True

    def preempt_last(self):
        v = self.running.pop()  # most recently admitted
        self.cache.release(v.path, self.now)
        self.priv_total -= v.priv
        v.path, v.priv, v.gen = [], 0, 0
        v.preempts += 1
        self.preemptions += 1
        self.waiting.append(v)
        return v

    def step(self):
        new = []
        while self.waiting and len(self.running) < MAX_BATCH:
            r = self.pick()
            if not self.admit(r):
                break
            self.waiting.remove(r)
            self.running.append(r)
            new.append(r)
        # decode growth: a request whose private tokens cross a block boundary needs a block
        for r in list(self.running):
            if r not in self.running:
                continue
            while _cdiv(r.tail + r.gen + 1, B) > r.priv:
                if self.used() >= self.cap and self.cache.evict(1, self.now) == 0:
                    if len(self.running) == 1:
                        raise RuntimeError("capacity too small for a single request")
                    if self.preempt_last() is r:
                        break
                    continue
                r.priv += 1
                self.priv_total += 1
        if not self.running:
            self.busy = False
            if self.waiting:
                raise RuntimeError("capacity too small to admit any request")
            return
        dt = DECODE_BASE_MS + DECODE_MS_PER_CTX_TOK * sum(r.prompt_len + r.gen for r in self.running)
        dt += PREFILL_MS_PER_TOK * sum(r.prompt_len - r.hit_now for r in new if r in self.running)
        t_end = self.now + dt / 1000.0
        self.max_used = max(self.max_used, self.used())
        done = []
        for r in self.running:
            r.gen += 1
            self.tokens_out += 1
            if r.gen == 1 and r.ttft < 0:
                r.ttft = t_end - r.arrival
            if r.gen == r.out_len:
                r.finish = t_end
                done.append(r)
        for r in done:
            self.running.remove(r)
            self.cache.release(r.path, t_end)
            self.priv_total -= r.priv
            r.priv = 0
        self.busy = True
        self.push(t_end, "step")

    def metrics(self):
        import numpy as np
        t = np.array([r.ttft for r in self.reqs])
        total_prompt = sum(r.prompt_len for r in self.reqs)
        makespan = max(r.finish for r in self.reqs) - min(r.arrival for r in self.reqs)
        out = sum(r.out_len for r in self.reqs)
        return dict(
            hit_rate=sum(r.cached_tokens for r in self.reqs) / total_prompt,
            ttft_p50=float(np.percentile(t, 50)), ttft_p99=float(np.percentile(t, 99)),
            throughput=out / makespan, makespan=makespan,
            preemptions=self.preemptions, evictions=self.cache.evictions,
        )
