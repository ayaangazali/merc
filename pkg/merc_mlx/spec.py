import time
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import generation_stream
from mlx_lm.models.cache import ArraysCache, CacheList
from mlx_lm.models.qwen4_exp import layers as L
from merc_mlx import ssdkv

_keep_last = L._keep_last
_gdu = L.gated_delta_update


def _keep_all(x, *, n, lengths):
    return x if ssdkv.VERIFY == "batch" else _keep_last(x, n=n, lengths=lengths)


def _gdu_steps(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, **kw):
    if ssdkv.VERIFY != "batch":
        return _gdu(q, k, v, a, b, A_log, dt_bias, state, mask, **kw)
    outs, states = [], []
    for t in range(q.shape[1]):
        o, state = _gdu(q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], a[:, t : t + 1], b[:, t : t + 1], A_log, dt_bias, state, None, **kw)
        outs.append(o)
        states.append(state)
    return mx.concatenate(outs, axis=1), mx.stack(states)


def _rows(x):
    return x.reshape(-1, 1, x.shape[-1])


def _bq(self, x):
    R, shape = x.size // x.shape[-1], x.shape[:-1]
    w = [None if t is None else mx.broadcast_to(t, (R,) + t.shape) for t in (self["weight"], self["scales"], self.get("biases"))]
    y = mx.quantized_matmul(_rows(x), w[0], scales=w[1], biases=w[2], transpose=True, group_size=self.group_size, bits=self.bits, mode=self.mode)
    y = y.reshape(*shape, -1)
    return y + self["bias"] if "bias" in self else y


def _per_row(f, cls):
    def call(self, x, *a, **k):
        if ssdkv.VERIFY not in STEP or x.ndim < 3 or x.shape[1] == 1:
            return f(self, x, *a, **k)
        if ssdkv.VERIFY == "bexact" and cls is nn.QuantizedLinear:
            return _bq(self, x)
        if ssdkv.VERIFY == "bexact" and cls is not nn.Linear:
            return f(self, x, *a, **k)
        outs = [f(self, x[:, i : i + 1], *a, **k) for i in range(x.shape[1])]
        if isinstance(outs[0], tuple):
            return tuple(mx.concatenate(p, axis=1) for p in zip(*outs))
        return mx.concatenate(outs, axis=1)
    return call


def _stepped(cache, slots, n, step):
    outs, hist = [], []
    for i in range(n):
        outs.append(step(i))
        hist.append([cache[j] for j in slots])
    cache.steps = {**getattr(cache, "steps", {}), **{j: [h[m] for h in hist] for m, j in enumerate(slots)}}
    return mx.concatenate(outs, axis=1)


_gdn = L.GatedDeltaNet.__call__
_ple = L.PLELayer.__call__


STEP = {"exact", "bexact"}


def _gdn_steps(self, x, mask=None, cache=None):
    if ssdkv.VERIFY not in STEP or x.shape[1] == 1:
        return _gdn(self, x, mask, cache)
    return _stepped(cache, (0, 1), x.shape[1], lambda i: _gdn(self, x[:, i : i + 1], None, cache))


def _ple_steps(self, hidden, ids, cache=None, *, mask=None):
    if ssdkv.VERIFY not in STEP or hidden.shape[1] == 1:
        return _ple(self, hidden, ids, cache, mask=mask)
    return _stepped(cache, (2, 3), hidden.shape[1], lambda i: _ple(self, hidden[:, i : i + 1], ids[:, i : i + 1], cache))


L._keep_last = _keep_all
L.gated_delta_update = _gdu_steps
for cls in (nn.Linear, nn.QuantizedLinear, L.RMSNorm, L.SparseMoeBlock, L.GatedResidual):
    cls.__call__ = _per_row(cls.__call__, cls)
L.GatedDeltaNet.__call__ = _gdn_steps
L.PLELayer.__call__ = _ple_steps


def rollback(caches, S, a):
    for c in caches:
        if isinstance(c, ArraysCache) and hasattr(c, "steps"):
            for j, h in c.steps.items():
                c.cache[j] = h[a - 1]
            del c.steps
        elif isinstance(c, ArraysCache):
            c.cache = [x if x is None else x[a - 1] if x.ndim == 5 else mx.contiguous(x[:, a : a + x.shape[1] - S]) for x in c.cache]
        elif isinstance(c, CacheList) and isinstance(c[0], ssdkv.DiskKV):
            off = c[0].offset - S + a
            c[0].rollback(off)
            if isinstance(c[1], ssdkv.SlimIdx):
                c[1].rollback(off, c[0].r)
            else:
                c[1].trim(S - a)
        else:
            c.trim(S - a)


def snapshot(cache):
    out = []
    for c in cache:
        if isinstance(c, ArraysCache):
            out.append(list(c.cache))
        elif isinstance(c[0], ssdkv.DiskKV):
            out.append((c[0].offset, c[1].offset, c[1].tail, c[1].n_blocks))
        else:
            out.append((c[0].offset, c[1].offset))
    return out


def restore(cache, snap):
    for c, v in zip(cache, snap):
        if isinstance(c, ArraysCache):
            c.cache = list(v)
            c.__dict__.pop("steps", None)
        elif isinstance(c[0], ssdkv.DiskKV):
            c[0].rollback(v[0])
            c[1].offset, c[1].tail, c[1].n_blocks = v[1:]
        else:
            c[0].offset, c[1].offset = v


class Lookup:
    def __init__(self, ids, nmin=2, nmax=4):
        self.t, self.nmin, self.nmax, self.idx, self.done = [], nmin, nmax, {}, 0
        self.extend(ids)

    def extend(self, ids):
        self.t.extend(ids)
        for i in range(max(self.done, self.nmin), len(self.t)):
            for n in range(self.nmin, min(self.nmax, i) + 1):
                self.idx[tuple(self.t[i - n : i])] = i
        self.done = len(self.t)

    def __call__(self, k):
        for n in range(self.nmax, self.nmin - 1, -1):
            p = self.idx.get(tuple(self.t[-n:]))
            if p is not None:
                return self.t[p : p + k]
        return []


def _greedy(logits):
    return mx.argmax(logits - mx.logsumexp(logits, axis=-1, keepdims=True), axis=-1)


def generate(model, prompt, cache, max_tokens, k=4, prefill_step=2048, drafter=None, stats=None, eos=(), history=(), exact=True):
    prompt = list(prompt)
    look = Lookup(list(history) + prompt) if drafter is None else None
    stats = {} if stats is None else stats
    stats.update(forwards=0, verifies=0, drafted=0, accepted=0)
    with mx.stream(generation_stream):
        ids = mx.array(prompt)
        while ids.shape[0] > 1:
            n = min(prefill_step, ids.shape[0] - 1)
            model(ids[:n][None], cache=cache)
            mx.eval([c.state for c in cache])
            ids = ids[n:]
            mx.clear_cache()
        y = _greedy(model(ids[None], cache=cache)[0, -1]).item()
        stats["t_first"] = time.perf_counter()
        out = [y]
        while len(out) < max_tokens and y not in eos:
            if look is not None:
                look.extend([y])
            m = max_tokens - len(out) - 1
            if look is not None or m < k or not hasattr(drafter, "draft_lazy"):
                d, dl = (look(k) if look is not None else drafter(out, k))[:m], None
            else:
                dl, d = drafter.draft_lazy(out, k), [0] * k
            ssdkv.VERIFY = bool(d) and (exact if isinstance(exact, str) else "exact" if exact else "batch")
            try:
                inp = mx.array([[y] + d]) if dl is None else mx.concatenate([mx.array([y]), dl])[None]
                gg = _greedy(model(inp, cache=cache)[0])
                if dl is None:
                    g = gg.tolist()
                else:
                    mx.eval(dl, gg)
                    d, g = dl.tolist(), gg.tolist()
            finally:
                ssdkv.VERIFY = False
            n = 0
            while n < len(d) and d[n] == g[n] and d[n] not in eos:
                n += 1
            if d:
                rollback(cache, len(d) + 1, n + 1)
                stats["verifies"] += 1
            stats["forwards"] += 1
            stats["drafted"] += len(d)
            stats["accepted"] += n
            if look is not None:
                look.extend(d[:n])
            y = g[n]
            out += d[:n] + [y]
    return out[:max_tokens]
