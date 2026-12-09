import fcntl, os, time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
from mlx_lm.layers.common import SwiGLU
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort
from mlx_lm.models.qwen4_exp import layers as L
from mlx_lm.models.qwen4_exp import model as M

import ssdkv
from ple_disk import _tensors

F_NOCACHE = 48
NAMES = [(p, k) for p in ("gate_proj", "up_proj", "down_proj") for k in ("weight", "scales", "biases")]
_NP = {"U32": np.uint32, "BF16": np.uint16}
_RAW = {"U32": mx.uint32, "BF16": mx.uint16}
BG = ThreadPoolExecutor(1)
QUEUE = []
TOK = {"n": 0, "miss": 0, "strict": 0, "f_miss": False, "f_strict": False}
SCHED = []
KVQ = []
AHEAD = [1]
ACTIVE = []
FULL = {"mx": None, "np": None, "next": None, "prev": None}
_act = SwiGLU()


def _key(li, p, k):
    return f"model.layers.{li}.mlp.switch_mlp.{p}.{k}"


def build(path, outdir, n_layers):
    os.makedirs(outdir, exist_ok=True)
    t = _tensors(path)
    for li in range(n_layers):
        dst = f"{outdir}/layer{li:02d}.bin"
        if os.path.exists(dst):
            continue
        src = [np.memmap(f, dtype=_NP[dt], mode="r", offset=off, shape=tuple(sh)) for f, off, dt, sh in (t[_key(li, p, k)] for p, k in NAMES)]
        fd = os.open(dst + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        fcntl.fcntl(fd, F_NOCACHE, 1)
        for e0 in range(0, src[0].shape[0], 16):
            buf = memoryview(b"".join(np.ascontiguousarray(s[e]).tobytes() for e in range(e0, min(src[0].shape[0], e0 + 16)) for s in src))
            while len(buf):
                buf = buf[os.write(fd, buf):]
        os.fsync(fd)
        os.close(fd)
        os.rename(dst + ".tmp", dst)


class Experts:
    def __init__(self, file, specs, C, quant, li, direct=True):
        self.fd = os.open(file, os.O_RDONLY)
        if direct:
            fcntl.fcntl(self.fd, F_NOCACHE, 1)
        self.specs, self.quant, self.li = specs, quant, li
        sizes = [int(np.prod(sh)) * np.dtype(_NP[dt]).itemsize for sh, dt in specs]
        self.R = sum(sizes)
        self.offs = np.cumsum([0] + sizes[:-1]).tolist()
        self.E = os.fstat(self.fd).st_size // self.R
        self.C = C
        self.pool = [mx.zeros((C,) + sh, _RAW[dt]) for sh, dt in specs]
        self.slot_tab = mx.full((self.E,), -1, mx.int32)
        mx.eval(self.pool, self.slot_tab)
        self.np = [np.asarray(p) for p in self.pool]
        self.slot_of = np.asarray(self.slot_tab)
        self.expert_of = np.full(C, -1, np.int64)
        self.stamp = np.zeros(C, np.int64)
        self.clock = 1
        self.hot = np.zeros(self.E)
        self.pending = []
        self.busy = np.zeros(C, bool)
        self.tag = np.zeros(C, np.int8)
        self.last = None
        self.check = self.next = self.next_gate = self.next2 = self.next2_gate = None
        self.reset()

    def reset(self):
        self.stats = {"hit": 0, "miss": 0, "miss_prev_tok": 0, "pf1": 0, "pf2": 0, "used1": 0, "used2": 0,
                      "t_sync": 0.0, "t_ensure": 0.0, "t_read": 0.0, "t_wait": 0.0, "bytes": 0}

    def read(self, experts, slots, dst):
        e = np.asarray(experts, np.int64)
        sl = np.asarray(slots, np.int64)
        off = np.concatenate([e * self.R + o for o in self.offs])
        ln = np.concatenate([np.full(len(e), x[0].nbytes, np.int64) for x in dst])
        ptr = np.concatenate([x.ctypes.data + sl * x.strides[0] for x in dst]).astype(np.int64)
        if ssdkv._lib().batch_pread(self.fd, len(off), off.ctypes.data, ln.ctypes.data, ptr.ctypes.data):
            raise IOError(f"short read in layer {self.li}")
        self.stats["bytes"] += len(e) * self.R

    def _victims(self, n, protect):
        c = np.flatnonzero(~protect)
        return c[np.argsort(self.stamp[c], kind="stable")[:n]]

    def _map(self, experts, slots):
        old = self.expert_of[slots]
        self.slot_of[old[old >= 0]] = -1
        self.expert_of[slots] = experts
        self.slot_of[experts] = slots
        self.stamp[slots] = self.clock
        self.tag[slots] = 0

    def wait(self):
        for f in self.pending:
            f.result()
        self.pending = []
        self.busy[:] = False

    def prefetch(self, ex, src):
        miss = ex[self.slot_of[ex] < 0]
        if len(miss):
            v = self._victims(len(miss), self.busy)
            miss = miss[: len(v)]
            self._map(miss, v)
            self.busy[v] = True
            self.tag[v] = src
            self.pending.append(BG.submit(self.read, miss, v, self.np))
            self.stats[f"pf{src}"] += len(miss)

    def ensure(self, ex):
        self.clock += 1
        t = time.perf_counter()
        self.wait()
        self.stats["t_wait"] += time.perf_counter() - t
        s = self.slot_of[ex]
        hit = s[s >= 0]
        self.stamp[hit] = self.clock
        tg = self.tag[hit]
        st = self.stats
        st["used1"] += int((tg == 1).sum())
        TOK["f_strict"] |= bool((tg > 0).any())
        st["used2"] += int((tg == 2).sum())
        self.tag[hit] = 0
        miss = ex[s < 0]
        st["hit"] += len(hit)
        st["miss"] += len(miss)
        if self.last is not None:
            st["miss_prev_tok"] += int(np.isin(miss, self.last).sum())
        self.last = ex
        if len(miss):
            TOK["f_miss"] = TOK["f_strict"] = True
            protect = np.zeros(self.C, bool)
            protect[hit] = True
            v = self._victims(len(miss), protect)
            if len(v) < len(miss):
                raise ValueError(f"expert pool of {self.C} too small for one step")
            self._map(miss, v)
            t = time.perf_counter()
            self.read(miss, v, self.np)
            st["t_read"] += time.perf_counter() - t

    def resolve(self):
        idx, p1, p2 = self.check
        self.check = None
        t = time.perf_counter()
        mx.eval(idx, *(p for p in (p1, p2) if p is not None))
        t1 = time.perf_counter()
        self.ensure(np.unique(np.array(idx)).astype(np.int64))
        self.stats["t_sync"] += t1 - t
        self.stats["t_ensure"] += time.perf_counter() - t1
        if p1 is not None:
            SCHED.append((self.next, p1, 1))
        if p2 is not None:
            SCHED.append((self.next2, p2, 2))

    def absorb(self, ids, buf):
        self.hot = 0.5 * self.hot + np.bincount(ids.reshape(-1), minlength=self.E)
        top = np.argsort(-self.hot, kind="stable")[: self.C]
        new = top[self.slot_of[top] < 0]
        if len(new):
            v = np.flatnonzero(~np.isin(self.expert_of, top))[: len(new)]
            self._map(new, v)
            for a, b in zip(self.np, buf):
                a[v] = b[new]


def _switch(x, indices, w, quant):
    gs, bits, mode = quant
    x = mx.expand_dims(x, (-2, -3))
    do_sort = indices.size >= 64
    idx, inv = indices, None
    if do_sort:
        x, idx, inv = _gather_sort(x, indices)
    mm = lambda h, j: mx.gather_qmm(h, w[3 * j], w[3 * j + 1].view(mx.bfloat16), w[3 * j + 2].view(mx.bfloat16), rhs_indices=idx,
                                    transpose=True, group_size=gs, bits=bits, mode=mode, sorted_indices=do_sort)
    up = mm(x, 1)
    gate = mm(x, 0)
    x = mm(_act(up, gate), 2)
    if do_sort:
        x = _scatter_unsort(x, inv, indices.shape)
    return x.squeeze(-2)


def flush():
    while QUEUE:
        QUEUE.pop().resolve()


def schedule():
    while SCHED:
        ek, p, src = SCHED.pop(0)
        ek.prefetch(np.unique(np.array(p)).astype(np.int64), src)


def kv_resolve():
    kvs = []
    while KVQ:
        q = KVQ.pop()
        while q:
            kv = q.pop()
            kv.resolve()
            kvs.append(kv)
    return kvs


def _finish_stream():
    if FULL["prev"] is not None:
        ek, y, idx, b = FULL["prev"]
        FULL["prev"] = None
        mx.eval(y)
        ek.absorb(np.array(idx), FULL["np"][b])


def _stream(ek, x, idx):
    F = FULL
    if F["mx"] is None:
        F["mx"] = [[mx.zeros((ek.E,) + sh, _RAW[dt]) for sh, dt in ek.specs] for _ in range(2)]
        mx.eval(F["mx"])
        F["np"] = [[np.asarray(a) for a in s] for s in F["mx"]]
    b = ek.li % 2
    n = F["next"]
    F["next"] = None
    if n is not None and n[0] is ek:
        n[1].result()
    else:
        _finish_stream()
        ek.read(np.arange(ek.E), np.arange(ek.E), F["np"][b])
    y = _switch(x, idx, F["mx"][b], ek.quant)
    mx.async_eval(y)
    _finish_stream()
    F["prev"] = (ek, y, idx, b)
    if ek.next is not None:
        F["next"] = (ek.next, BG.submit(ek.next.read, np.arange(ek.E), np.arange(ek.E), F["np"][1 - b]))
    return y


_stock_moe = L.SparseMoeBlock.__call__


def _moe(self, x):
    ek = self.__dict__.get("_ek")
    if ek is None:
        return _stock_moe(self, x)
    logits = self.gate(x.astype(mx.float32))
    idx = mx.stop_gradient(mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k])
    w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    if x.shape[0] * x.shape[1] == 1:
        if FULL["mx"] is not None:
            _finish_stream()
            FULL.update(mx=None, np=None, next=None)
        xf = x.astype(mx.float32)
        p1 = p2 = None
        if ek.next is not None:
            p1 = mx.argpartition(-ek.next_gate(xf), self.top_k - 1, axis=-1)[..., : self.top_k]
        if AHEAD[0] > 1 and ek.next2 is not None:
            p2 = mx.argpartition(-ek.next2_gate(xf), self.top_k - 1, axis=-1)[..., : self.top_k]
        flush()
        kvs = kv_resolve()
        mx.async_eval(idx, *(p for p in (p1, p2) if p is not None))
        for kv in kvs:
            kv.schedule()
        schedule()
        y = _switch(x, ek.slot_tab[idx].astype(mx.uint32), ek.pool, ek.quant)
        ek.check = (idx, p1, p2)
        QUEUE.append(ek)
    else:
        flush()
        y = _stream(ek, x, idx)
    out = (y * w[..., None]).sum(axis=-2).astype(x.dtype)
    return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)


L.SparseMoeBlock.__call__ = _moe

_prev_attn = L.Attention.__call__


def _attn(self, x, mask=None, cache=None):
    if x.shape[1] == 1:
        flush()
    out = _prev_attn(self, x, mask=mask, cache=cache)
    if x.shape[1] == 1:
        schedule()
        if ACTIVE and cache is not None and isinstance(cache[0], ssdkv.DiskKV):
            KVQ.append(cache[0].queue)
    return out


L.Attention.__call__ = _attn

_prev_model = M.Qwen4ExpModel.__call__


def _model_call(self, *a, **k):
    out = _prev_model(self, *a, **k)
    flush()
    for kv in kv_resolve():
        kv.schedule()
    schedule()
    _finish_stream()
    if ACTIVE and a[0].shape[1] == 1:
        TOK["n"] += 1
        TOK["miss"] += TOK["f_miss"]
        TOK["strict"] += TOK["f_strict"]
        TOK["f_miss"] = TOK["f_strict"] = False
    return out


M.Qwen4ExpModel.__call__ = _model_call


def offload(model, path, C, outdir, direct=True, ahead=1):
    AHEAD[0] = ahead
    ssdkv.FAST[0] = True
    build(path, outdir, len(model.layers))
    t = _tensors(path)
    eks = []
    for li, layer in enumerate(model.layers):
        mlp = layer.mlp
        sw = mlp.switch_mlp.gate_proj
        specs = [(tuple(t[_key(li, p, k)][3][1:]), t[_key(li, p, k)][2]) for p, k in NAMES]
        ek = Experts(f"{outdir}/layer{li:02d}.bin", specs, C, (sw.group_size, sw.bits, sw.mode), li, direct)
        del mlp["switch_mlp"]
        mlp.__dict__["_ek"] = ek
        eks.append((ek, mlp))
    for (ek, _), (nek, nmlp) in zip(eks, eks[1:]):
        ek.next, ek.next_gate = nek, nmlp.gate
    for (ek, _), (nek, nmlp) in zip(eks, eks[2:]):
        ek.next2, ek.next2_gate = nek, nmlp.gate
    ACTIVE.append(True)
    return [e for e, _ in eks]


def reset(model):
    TOK.update(n=0, miss=0, strict=0, f_miss=False, f_strict=False)
    for l in model.layers:
        if "_ek" in l.mlp.__dict__:
            l.mlp.__dict__["_ek"].reset()


def stats(model):
    eks = [l.mlp.__dict__["_ek"] for l in model.layers if "_ek" in l.mlp.__dict__]
    if not eks:
        return {}
    t = {k: sum(e.stats[k] for e in eks) for k in eks[0].stats}
    return {"expert_miss_rate": round(t["miss"] / max(1, t["hit"] + t["miss"]), 4), "expert_miss_prev_tok": t["miss_prev_tok"],
            "expert_pf1": t["pf1"], "expert_used1": t["used1"], "expert_pf2": t["pf2"], "expert_used2": t["used2"],
            "expert_read_gib": round(t["bytes"] / 2**30, 2),
            "tok_with_miss": round(TOK["miss"] / max(1, TOK["n"]), 4), "tok_replay_frozen_pool": round(TOK["strict"] / max(1, TOK["n"]), 4),
            **{"expert_" + k: round(t[k], 2) for k in ("t_sync", "t_ensure", "t_read", "t_wait")}}
