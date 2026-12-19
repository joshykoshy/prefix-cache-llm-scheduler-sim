import random
import pytest
from kvsim.radix import RadixCache, POLICIES
from kvsim.sim import Sim
from kvsim.workload import make_workload


def blk(*xs):
    return tuple(xs)


@pytest.mark.parametrize("pol", POLICIES)
def test_pinned_never_evicted_and_accounting(pol):
    rng = random.Random(0)
    c = RadixCache(pol)
    held, now = [], 0.0
    for _ in range(400):
        now += 1
        op = rng.random()
        if op < 0.5:
            blocks = [blk(rng.randrange(3), rng.randrange(3)) for _ in range(rng.randrange(1, 6))]
            path = c.match(blocks)
            c.pin(path, now)
            path = path + c.insert(path, blocks[len(path):], now)
            held.append(path)
        elif op < 0.75 and held:
            c.release(held.pop(rng.randrange(len(held))), now)
        else:
            c.evict(rng.randrange(1, 5), now)
        pinned = {id(n) for p in held for n in p}
        for p in held:
            for n in p:
                assert n.parent.children.get(n.key) is n, "pinned node was evicted"
        assert c.size == c.count_nodes()
        # refcount == number of holders
        for p in held:
            for n in p:
                assert n.ref == sum(n in q for q in held)
        assert all(n.ref == 0 and not n.children for n in c.leaves)


def test_evict_leaf_only_order():
    c = RadixCache("lru")
    p = c.insert([], [blk(1), blk(2)], 0.0)
    c.release(p, 1.0)
    assert c.evict(1, 2.0) == 1 and c.match([blk(1), blk(2)]) == p[:1]


def run(seed=5, cap=1500, pol="lru", sched="fcfs", n=300):
    reqs = make_workload(seed, n=n, rate=20.0)
    s = Sim(reqs, cap, pol, sched)
    return s, reqs, s.run()


@pytest.mark.parametrize("sched", ["fcfs", "sjf", "lpm"])
def test_conservation(sched):
    s, reqs, m = run(sched=sched)
    assert all(r.finish > 0 and r.gen == r.out_len for r in reqs)  # every request completes
    assert s.tokens_out >= sum(r.out_len for r in reqs)  # >= because preempted work is redone
    assert not s.running and not s.waiting and s.priv_total == 0
    assert all(n.ref == 0 for n in _nodes(s.cache))  # all pins released
    assert s.cache.size == s.cache.count_nodes()
    assert s.max_used <= s.cap
    assert all(r.ttft >= 0 and r.finish >= r.arrival for r in reqs)


def test_tokens_out_equals_in_without_preemption():
    s, reqs, m = run(cap=40000)
    assert m["preemptions"] == 0 and s.tokens_out == sum(r.out_len for r in reqs)


def test_preemption_path_exercised():
    assert run(cap=700, n=200)[2]["preemptions"] > 0


def test_determinism():
    assert run()[2] == run()[2]


def _nodes(c):
    st, out = [c.root], []
    while st:
        n = st.pop()
        out += n.children.values()
        st += n.children.values()
    return out
