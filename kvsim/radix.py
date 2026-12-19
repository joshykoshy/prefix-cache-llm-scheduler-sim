"""Block-granular radix tree (a trie whose alphabet is a block of B tokens) used as a KV prefix cache.
Each node = one KV block. ref>0 pins a node; only unpinned leaves can be evicted."""
import heapq


class Node:
    __slots__ = ("key", "parent", "children", "ref", "hits", "last", "depth")

    def __init__(self, key, parent, depth):
        self.key, self.parent, self.children = key, parent, {}
        self.ref, self.hits, self.last, self.depth = 0, 0, 0.0, depth


def lru(n, now):  # evict smallest score first
    return n.last


def lfu(n, now):
    return (n.hits, n.last)


def cost_benefit(n, now):
    # GDSF-like: value = hits * recompute_cost / staleness. Deeper blocks cost more to recompute
    # (attention over longer context), idle blocks lose value.
    return (n.hits + 1) * (1 + n.depth / 64) / (now - n.last + 1.0)


POLICIES = {"lru": lru, "lfu": lfu, "cost": cost_benefit}


class RadixCache:
    def __init__(self, policy="lru"):
        self.root = Node(None, None, 0)
        self.size = 0
        self.score = POLICIES[policy]
        self.leaves = set()  # unpinned leaves = eviction candidates
        self.evictions = 0

    def match(self, blocks):
        """Longest cached prefix as a node list. Read-only."""
        path, n = [], self.root
        for b in blocks:
            n = n.children.get(b)
            if n is None:
                break
            path.append(n)
        return path

    def pin(self, nodes, now):
        for n in nodes:
            n.ref += 1
            n.last = now
            self.leaves.discard(n)

    def insert(self, parent_nodes, blocks, now):
        """Append new pinned nodes for `blocks` below the last of parent_nodes."""
        p = parent_nodes[-1] if parent_nodes else self.root
        new = []
        for b in blocks:
            assert b not in p.children
            n = Node(b, p, p.depth + 1)
            n.ref, n.last = 1, now
            p.children[b] = n
            self.leaves.discard(p)
            p = n
            new.append(n)
            self.size += 1
        return new

    def release(self, nodes, now):
        for n in nodes:
            assert n.ref > 0
            n.ref -= 1
            n.last = now
            if n.ref == 0 and not n.children:
                self.leaves.add(n)

    def evict(self, k, now):
        """Evict up to k blocks; returns number evicted. Never touches pinned nodes."""
        done = 0
        while done < k and self.leaves:
            for n in heapq.nsmallest(k - done, self.leaves, key=lambda x: self.score(x, now)):
                assert n.ref == 0 and not n.children
                del n.parent.children[n.key]
                self.leaves.discard(n)
                self.size -= 1
                done += 1
                p = n.parent
                if p is not self.root and p.ref == 0 and not p.children:
                    self.leaves.add(p)
        self.evictions += done
        return done

    def count_nodes(self):  # for invariant checks
        stack, c = [self.root], 0
        while stack:
            n = stack.pop()
            c += len(n.children)
            stack.extend(n.children.values())
        return c
