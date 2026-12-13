import collections
import ctypes
import fcntl
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp import layers as L
from mlx_lm.models.qwen4_exp import model as M

_BITS = {2: (np.uint16, mx.uint16), 4: (np.uint32, mx.uint32)}


F_NOCACHE = 48
VERIFY = False
FAST = [False]
BATN = [False]
ZERO_MASKED = not mx.metal.is_available()
SORT = [True]
CREAD = [True]
AUTO_CAP_GIB = 10
_LIB = []


def nocache(fd):
    if sys.platform == "darwin":
        fcntl.fcntl(fd, F_NOCACHE, 1)


CLT = "/Library/Developer/CommandLineTools"


def _lib():
    if not _LIB:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rd.c")
        mac = sys.platform == "darwin"
        so = src[:-2] + (".dylib" if mac else ".so")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            cmd = ["cc", "-O2", "-shared", "-o", so, src] + ([] if mac else ["-fPIC", "-fopenmp"])
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode and mac and os.path.isdir(CLT):
                r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "DEVELOPER_DIR": CLT})
            if r.returncode:
                raise RuntimeError(f"merc could not build {os.path.basename(so)} with cc: {(r.stderr or '').strip()[:400]}")
        lib = ctypes.CDLL(so)
        lib.batch_pread.argtypes = [ctypes.c_int, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.batch_pread.restype = ctypes.c_int
        _LIB.append(lib)
    return _LIB[0]


class DiskKV:
    def __init__(self, max_tokens=1 << 20, directory=None, pool_blocks=16384, r=4, direct=sys.platform == "darwin", workers=16):
        self.offset = 0
        self.max_tokens = max_tokens
        self.directory = directory
        self.C = pool_blocks
        self.r = r
        self.direct = direct
        self.fd = None
        self.pool = None
        self.bytes_read = 0
        self.last = None
        self.next = None
        self.pending = None
        self.check = None
        self.staged = None
        self.writes = collections.deque()
        self.cand = np.zeros(0, np.int64)
        self.keep = 1
        self.hot = None
        self.full = False
        self.row_pending = None
        self.queue = []
        self.hist_prefetch = True
        self.workers = workers
        self.io = ThreadPoolExecutor(workers)
        self.bg = ThreadPoolExecutor(1)
        self.clock = 0
        self.stats = {"decode_new": 0, "decode_total": 0, "prefill_frac_sum": 0.0, "prefill_chunks": 0,
                      "sync_hit": 0, "sync_miss": 0, "prefetched": 0, "prefill_prefetched": 0, "t_sync": 0.0, "t_ensure": 0.0, "t_wait": 0.0, "t_read": 0.0}

    def _open(self, k):
        H, D = k.shape[1], k.shape[3]
        self.dtype = k.dtype
        npt, self.raw = _BITS[k.dtype.size]
        self.shape = (self.r, 2, H, D)
        self.bblk = self.r * 2 * H * D * np.dtype(npt).itemsize
        self.rowb = self.bblk // self.r
        self.fd, self.path = tempfile.mkstemp(prefix="qwen4kv-", suffix=".bin", dir=self.directory)
        if self.direct:
            nocache(self.fd)
        nb = -(-self.max_tokens // self.r)
        os.ftruncate(self.fd, nb * self.bblk)
        self.npt = npt
        self.pool = None
        self.slot_tab = mx.full((nb,), -1, mx.int32)
        mx.eval(self.slot_tab)
        self.slot_of = np.asarray(self.slot_tab)
        self.block_of = np.full(self.C, -1, np.int64)
        self.stamp = np.zeros(self.C, np.int64)

    def append(self, k, v, lazy=False):
        if self.fd is None:
            self._open(k)
        S = k.shape[2]
        if self.offset + S > self.max_tokens:
            raise ValueError(f"context over max_tokens={self.max_tokens}")
        self.staged = mx.stack([k[0], v[0]]).transpose(2, 0, 1, 3).view(self.raw)
        if not lazy:
            self.commit()

    def commit(self):
        if self.staged is None:
            return
        rows = np.ascontiguousarray(np.array(self.staged))
        self.staged = None
        S = rows.shape[0]
        _pwrite(self.fd, memoryview(rows).cast("B"), self.offset * self.rowb)
        b0, b1 = self.offset // self.r, (self.offset + S - 1) // self.r
        for b in range(b0, b1 + 1 if self.pool is not None else b0):
            sl = self.slot_of[b]
            if sl >= 0:
                t0 = max(b * self.r, self.offset)
                t1 = min((b + 1) * self.r, self.offset + S)
                self.pool_np[sl, t0 - b * self.r : t1 - b * self.r] = rows[t0 - self.offset : t1 - self.offset]
        if self.pool is not None and (self.slot_of[b0 : b1 + 1] < 0).any():
            self.full = False
        self.offset += S

    def read(self, blocks, out=None):
        out = np.empty((len(blocks),) + self.shape, self.npt) if out is None else out
        if not len(blocks):
            return out
        buf = memoryview(out).cast("B")
        cut = np.flatnonzero(np.diff(blocks) != 1) + 1
        step = max(1, (8 << 20) // self.bblk)
        jobs = [(i, min(e, i + step)) for s0, e in zip(np.r_[0, cut], np.r_[cut, len(blocks)]) for i in range(s0, e, step)]
        rd = lambda js: [_pread(self.fd, buf[i * self.bblk : j * self.bblk], int(blocks[i]) * self.bblk) for i, j in js]
        list(self.io.map(rd, [jobs[g :: self.workers] for g in range(min(self.workers, len(jobs)))]))
        self.bytes_read += len(blocks) * self.bblk
        return out

    def _alloc_pool(self):
        if self.pool is None:
            self.pool = mx.zeros((self.C,) + self.shape, self.raw)
            mx.eval(self.pool)
            self.pool_np = np.asarray(self.pool)
            if self.hot is not None:
                nb = len(self.hot)
                blocks = np.arange(nb) if nb <= self.C else np.sort(np.argpartition(-self.hot, self.C - 1)[: self.C])
                self.read(blocks, self.pool_np[: len(blocks)])
                self.block_of[: len(blocks)] = blocks
                self.slot_of[blocks] = np.arange(len(blocks))
                self.full = nb <= self.C
                self.hot = None

    def _insert(self, blocks, data=None):
        self._alloc_pool()
        new = self.slot_of[blocks] < 0
        blocks = blocks[new]
        victims = self._victims(len(blocks))
        blocks = blocks[: len(victims)]
        old = self.block_of[victims]
        if (old >= 0).any():
            self.full = False
        self.slot_of[old[old >= 0]] = -1
        if data is None:
            off = blocks * self.bblk
            ln = np.full(len(blocks), self.bblk, np.int64)
            ptr = self.pool_np.ctypes.data + victims * self.bblk
            t = time.perf_counter()
            if _lib().batch_pread(self.fd, len(blocks), off.ctypes.data, ln.ctypes.data, ptr.ctypes.data):
                raise OSError("short read from KV file")
            self.stats["t_read"] += time.perf_counter() - t
            self.bytes_read += len(blocks) * self.bblk
        else:
            self.pool_np[victims] = data[new][: len(victims)]
        self.block_of[victims] = blocks
        self.slot_of[blocks] = victims
        self.stamp[victims] = self.clock
        return len(victims)

    def _victims(self, n):
        c = self.cand[self.stamp[self.cand] < self.keep]
        if len(c) < n:
            K = min(self.C, max(4096, 4 * n))
            c = np.argpartition(self.stamp, K - 1)[:K]
            c = c[self.stamp[c] < self.keep]
        self.cand = c[n:]
        return c[:n]

    def _write(self, b, rows, pos):
        self._flush_writes(())
        self.writes.append((b, self.bg.submit(_pwrite, self.fd, memoryview(rows).cast("B"), pos * self.rowb)))

    def _flush_writes(self, blocks=None):
        while self.writes and self.writes[0][1].done():
            self.writes.popleft()[1].result()
        for b, f in list(self.writes):
            if blocks is None or b in blocks:
                f.result()

    def ensure(self, blocks):
        self.clock += 1
        self.keep = self.clock
        s = self.slot_of[blocks]
        self.stamp[s[s >= 0]] = self.clock
        t = time.perf_counter()
        self.wait()
        self.stats["t_wait"] += time.perf_counter() - t
        miss = np.unique(blocks[self.slot_of[blocks] < 0])
        if len(miss):
            self._flush_writes(set(miss.tolist()))
            t = time.perf_counter()
            if CREAD[0]:
                self._insert(miss)
            else:
                data = self.read(miss)
                self.stats["t_read"] += time.perf_counter() - t
                self._insert(miss, data)
            if (self.slot_of[miss] < 0).any():
                raise ValueError(f"pool of {self.C} blocks too small for one step")
        return self.slot_of[blocks], len(blocks) - len(miss), len(miss)

    def resolve(self):
        pos, blk, row, _ = self.check
        t = time.perf_counter()
        mx.eval(blk, row)
        t1 = time.perf_counter()
        rows = np.array(row)
        b, j = divmod(pos, self.r)
        if self.slot_of[b] < 0 and j == 0:
            self._insert(np.array([b]), np.zeros((1,) + self.shape, self.npt))
        if self.slot_of[b] >= 0:
            self.pool_np[self.slot_of[b], j] = rows[0]
        self._write(b, rows, pos)
        _, h, m = self.ensure(np.array(blk).astype(np.int64))
        st = self.stats
        st["t_sync"] += t1 - t
        st["t_ensure"] += time.perf_counter() - t1
        st["sync_hit"] += h
        st["sync_miss"] += m

    def schedule(self):
        _, blk, _, marg = self.check
        self.check = None
        used = np.unique(np.array(blk))
        if self.last is not None:
            self.stats["decode_new"] += int(np.setdiff1d(used, self.last, assume_unique=True).size)
            self.stats["decode_total"] += int(used.size)
        self.last = used
        if marg is not None:
            self.prefetch(np.unique(np.array(marg)).astype(np.int64))

    def _alloc(self, S):
        buf = mx.zeros((2, self.shape[2], self.offset + S, self.shape[3]), self.raw)
        mx.eval(buf)
        return buf

    def _read_rows(self, buf, n):
        dst = np.asarray(buf)
        step = max(1, (8 << 20) // self.rowb)

        def job(t0):
            t1 = min(n, t0 + step)
            tmp = np.empty((t1 - t0,) + self.shape[1:], self.npt)
            _pread(self.fd, memoryview(tmp).cast("B"), t0 * self.rowb)
            dst[:, :, t0:t1] = tmp.transpose(1, 2, 0, 3)

        list(self.io.map(job, range(0, n, step)))
        self.bytes_read += n * self.rowb

    def prefetch_history(self, S):
        if self.offset and self.pending is None and self.hist_prefetch:
            buf = self._alloc(S)
            self.pending = ("hist", buf, self.bg.submit(self._read_rows, buf, self.offset))

    def settle(self):
        if self.row_pending is None:
            return
        pos, row = self.row_pending
        self.row_pending = None
        rows = np.array(row)
        b, j = divmod(pos, self.r)
        self.pool_np[self.slot_of[b], j] = rows[0]
        self._write(b, rows, pos)

    def history(self, new):
        self.settle()
        if self.offset == 0:
            return new
        self._flush_writes()
        S = new.shape[2]
        p = self.pending
        if p is not None and p[0] == "hist" and p[1].shape[2] == self.offset + S:
            self.pending = None
            p[2].result()
            buf = p[1]
            self.stats["prefill_prefetched"] += 1
        else:
            self.wait()
            buf = self._alloc(S)
            self._read_rows(buf, self.offset)
        np.asarray(buf)[:, :, self.offset :] = np.array(new.view(self.raw))
        return buf.view(self.dtype)

    def prefetch(self, blocks):
        self.wait()
        miss = blocks[self.slot_of[blocks] < 0]
        if len(miss):
            self.pending = ("blocks", miss, self.bg.submit(self.read, miss))

    def wait(self):
        if self.pending is not None and self.pending[0] == "hist":
            self.pending[2].result()
            self.pending = None
        if self.pending is not None:
            _, miss, fut = self.pending
            self.pending = None
            self.clock += 1
            self.stats["prefetched"] += self._insert(miss, fut.result())

    def rollback(self, offset):
        self.settle()
        self.offset = offset
        self.last = None
        if self.pool is None:
            return
        b = -(-offset // self.r)
        gone = b + np.flatnonzero(self.slot_of[b:] >= 0)
        sl = self.slot_of[gone]
        self.slot_of[gone] = -1
        self.block_of[sl] = -1
        self.stamp[sl] = 0

    def close(self):
        self.row_pending = None
        self.wait()
        self._flush_writes()
        self.io.shutdown()
        self.bg.shutdown()
        if self.fd is not None:
            os.close(self.fd)
            os.unlink(self.path)
            self.fd = None

    @property
    def state(self):
        return []


def _pread(fd, buf, off):
    while len(buf):
        n = os.preadv(fd, [buf], off)
        if n <= 0:
            raise OSError("short read from KV file")
        buf, off = buf[n:], off + n


def _pwrite(fd, buf, off):
    while len(buf):
        n = os.pwrite(fd, buf, off)
        buf, off = buf[n:], off + n


_stock_call = L.Attention.__call__


def _masked(a, valid):
    keys, values = a[:, 0].transpose(1, 0, 2)[None], a[:, 1].transpose(1, 0, 2)[None]
    if ZERO_MASKED:
        m = valid.reshape(1, 1, -1, 1)
        keys, values = mx.where(m, keys, 0), mx.where(m, values, 0)
    return keys, values


def _call(self, x, mask=None, cache=None):
    if cache is None or not isinstance(cache[0], DiskKV):
        return _stock_call(self, x, mask=mask, cache=cache)
    kv, idx_cache = cache[0], cache[1]
    B, S, _ = x.shape
    if B != 1:
        raise ValueError("DiskKV supports batch size 1")
    verify = VERIFY and 1 < S <= 16
    if verify:
        kv.settle()
        t = time.perf_counter()
        kv.wait()
        kv.stats["t_wait"] += time.perf_counter() - t
    offset = kv.offset
    q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
    gate = gate.reshape(B, S, -1)
    q = self.q_norm(q).transpose(0, 2, 1, 3)
    k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
    kv_len = offset + S
    full = (S > 1 and not verify) or kv_len <= self.indexer.token_budget
    a = kv.history(mx.stack([k[0], v[0]])) if full else None
    if full or verify:
        kv.append(k, v, lazy=not full)
    selection = self.indexer(x, idx_cache)
    if verify and selection is not None:
        out = _verify_attention(self, kv, q, kv_len, *selection)
    elif S > 1:
        if kv.next is not None:
            kv.next[1][0].prefetch_history(S)
        keys, values = a[0][None], a[1][None]
        if selection is None:
            out = scaled_dot_product_attention(q, keys, values, cache=None, scale=self.scale, mask=mask)
        else:
            tok, valid = selection
            st = kv.stats
            c = np.bincount(np.array(tok).reshape(-1) // kv.r, minlength=-(-kv_len // kv.r)).astype(np.float32)
            st["prefill_frac_sum"] += float((c > 0).mean())
            if kv.hot is not None:
                c[: len(kv.hot)] += 0.5 * kv.hot
            kv.hot = c
            st["prefill_chunks"] += 1
            if kv_len >= self._min_context(q, keys, values):
                out = self._sparse_attention(q, keys, values, tok, valid)
            else:
                out = scaled_dot_product_attention(q, keys, values, cache=None, scale=self.scale, mask=L._key_mask(tok, valid, kv_len))
    elif selection is None:
        keys, values = a[0][None], a[1][None]
        out = scaled_dot_product_attention(q, keys, values, cache=None, scale=self.scale, mask=mask)
    else:
        tok, valid = selection
        row = mx.stack([k[0], v[0]]).transpose(2, 0, 1, 3).view(kv.raw)
        blk = tok[0, 0, :: kv.r] // kv.r
        marg = idx_cache.margin if isinstance(idx_cache, SlimIdx) else None
        if marg is not None:
            idx_cache.margin = None
        kv.settle()
        if FAST[0] and kv.pool is not None and kv.full and not kv.queue:
            b, j = divmod(offset, kv.r)
            free = np.flatnonzero(kv.block_of < 0)
            if kv.slot_of[b] >= 0 or len(free):
                if kv.slot_of[b] < 0:
                    kv.block_of[free[0]] = b
                    kv.slot_of[b] = free[0]
                a = kv.pool[mx.maximum(kv.slot_tab[blk], 0)]
                a = mx.where(((blk == b)[:, None] & (mx.arange(kv.r) == j))[..., None, None, None], row, a).view(kv.dtype)
                a = a.reshape((-1,) + a.shape[2:])
                keys, values = _masked(a, valid)
                out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=self.scale, mask=valid[:, None])
                kv.row_pending = (offset, row)
                kv.offset += 1
                out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
                return self.o_proj(out * mx.sigmoid(gate))
        prev = kv.queue.pop() if kv.queue else None
        if prev is not None:
            prev.resolve()
        mx.async_eval(blk, row, *(() if marg is None else (marg,)))
        if prev is not None:
            prev.schedule()
        kv._alloc_pool()
        a = kv.pool[mx.maximum(kv.slot_tab[blk], 0)].view(kv.dtype)
        a = a.reshape((-1,) + a.shape[2:])
        keys, values = _masked(a, valid)
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=self.scale, mask=valid[:, None])
        kv.check = (offset, blk, row, marg)
        kv.offset += 1
        kv.queue.append(kv)
    out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
    return self.o_proj(out * mx.sigmoid(gate))


def _verify_attention(self, kv, q, kv_len, tok, valid):
    r = self.indexer.compress_ratio
    blk = tok[0] // r
    hit = mx.zeros(((kv_len + r - 1) // r,), mx.int32).at[blk.reshape(-1)].add(1) > 0
    t = time.perf_counter()
    mx.eval(hit, kv.staged)
    kv.commit()
    kv.stats["t_sync"] += time.perf_counter() - t
    used = np.flatnonzero(np.array(hit))
    if used.size > kv.C:
        raise ValueError(f"verify reads {used.size} blocks, pool holds {kv.C}")
    pos = mx.cumsum(hit.astype(mx.int32)) - 1
    t = time.perf_counter()
    slots, h, m = kv.ensure(used)
    kv.stats["t_ensure"] += time.perf_counter() - t
    kv.stats["sync_hit"] += h
    kv.stats["sync_miss"] += m
    a = kv.pool[mx.array(slots)].view(kv.dtype)
    a = a.reshape((-1,) + a.shape[2:])
    keys, values = a[:, 0].transpose(1, 0, 2), a[:, 1].transpose(1, 0, 2)
    H, T, D = keys.shape
    rows = (mx.arange(H) * T)[None, :, None] + (mx.take(pos, blk) * r + tok[0] % r)[:, None]
    k = mx.take(keys.reshape(-1, D), rows, axis=0)
    v = mx.take(values.reshape(-1, D), rows, axis=0)
    qs, mask = q[0].transpose(1, 0, 2)[:, :, None], valid[0][:, None, None]
    if VERIFY in ("exact", "bexact") and not BATN[0]:
        out = mx.concatenate([mx.fast.scaled_dot_product_attention(qs[i : i + 1], k[i : i + 1], v[i : i + 1], scale=self.scale, mask=mask[i : i + 1]) for i in range(qs.shape[0])])
    else:
        out = mx.fast.scaled_dot_product_attention(qs, k, v, scale=self.scale, mask=mask)
    return out[:, :, 0].transpose(1, 0, 2)[None]


L.Attention.__call__ = _call


def flush(queue):
    while queue:
        kv = queue.pop()
        kv.resolve()
        kv.schedule()


_stock_model = M.Qwen4ExpModel.__call__


def _model_call(self, ids, cache=None, input_embeddings=None):
    out = _stock_model(self, ids, cache, input_embeddings)
    for c in cache or ():
        if isinstance(c, CacheList) and isinstance(c[0], DiskKV):
            flush(c[0].queue)
            break
    return out


M.Qwen4ExpModel.__call__ = _model_call




class SlimIdx:
    def __init__(self):
        self.offset = 0
        self.tail = None
        self.blocks = None
        self.n_blocks = 0
        self.margin_k = 0
        self.margin = None
        self.rows = None

    @property
    def state(self):
        return []

    def rollback(self, offset, r):
        rows, p0 = self.rows
        self.rows = None
        keep = offset % r
        self.tail = rows[:, offset - keep - p0 : offset - p0] if keep else None
        self.n_blocks = offset // r
        self.offset = offset

    def append(self, block_keys):
        n = block_keys.shape[1]
        if n == 0:
            return
        if self.blocks is None or self.n_blocks + n > self.blocks.shape[1]:
            grow = max(4096, n)
            B, _, d = block_keys.shape
            new = mx.zeros((B, (self.blocks.shape[1] if self.blocks is not None else 0) + grow, d), block_keys.dtype if self.blocks is None else self.blocks.dtype)
            if self.blocks is not None:
                new[:, : self.n_blocks] = self.blocks[:, : self.n_blocks]
            self.blocks = new
        self.blocks[:, self.n_blocks : self.n_blocks + n] = block_keys
        self.n_blocks += n


_stock_index = L.QSAIndexer.__call__


def _index(self, x, cache=None):
    if not isinstance(cache, SlimIdx):
        return _stock_index(self, x, cache)
    B, S, _ = x.shape
    r = self.compress_ratio
    qk = self.index_qk_proj(x)
    split = self.n_heads * self.head_dim
    q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
    raw_k = qk[..., split:].reshape(B, S, self.head_dim)
    offset = cache.offset
    need = r - 1
    prev = cache.tail if cache.tail is not None else mx.zeros((B, 0, self.head_dim), raw_k.dtype)
    rows = mx.concatenate([prev, raw_k], axis=1)
    if prev.shape[1] < need:
        rows = mx.pad(rows, [(0, 0), (need - prev.shape[1], 0), (0, 0)])
    m, d = rows.shape[1], rows.shape[2]
    windows = mx.as_strided(rows, (B, S, r, d), (m * d, d, d, 1))
    pooled = windows.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
    i0 = (r - 1 - offset) % r
    if i0 < S:
        cache.append(self.rope(self.k_layernorm(pooled), offset=offset - need)[:, i0::r])
    keep = (offset + S) % r
    cache.tail = rows[:, m - keep :] if keep else None
    cache.rows = (rows, offset + S - m) if VERIFY else None
    cache.offset = offset + S
    if VERIFY in ("exact", "bexact") and S > 1:
        sel = [_select(self, q[:, i : i + 1], cache, offset + i, 1) for i in range(S)]
        if all(x is not None for x in sel):
            return tuple(mx.concatenate(p, axis=1) for p in zip(*sel))
    return _select(self, q, cache, offset, S)


def _select(self, q, cache, offset, S):
    B, r = q.shape[0], self.compress_ratio
    kv_len = offset + S
    if kv_len <= self.token_budget:
        return None
    n_blocks = kv_len // r
    sort = SORT[0] and S == 1 and mx.default_device() == mx.gpu
    if sort != (cache.blocks.dtype == mx.float32) and S == 1:
        cache.blocks = cache.blocks.astype(mx.float32 if sort else mx.bfloat16)
    block_keys = cache.blocks[:, :n_blocks]
    q = self.q_layernorm(q).transpose(0, 2, 1, 3)
    q = self.rope(q, offset=offset).astype(mx.float32)
    n_complete = (offset + 1 + mx.arange(S)) // r
    all_visible = offset + 1 >= n_blocks * r
    n_complete = mx.broadcast_to(n_complete, (B, S))
    k = min(self.block_topk, n_blocks)
    step = n_blocks if S <= 16 else max(L._TOPK_KEY_BLOCK, k)
    best = ids = None
    for s0 in range(0, n_blocks, step):
        kb = block_keys[:, s0 : s0 + step]
        if best is not None:
            kb = mx.depends(kb, best)
        scores = q @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
        scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.head_dim)
        cols = mx.arange(s0, s0 + kb.shape[1])
        if not all_visible:
            scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        cols = mx.broadcast_to(cols, scores.shape)
        if best is not None:
            scores = mx.concatenate([best, scores], axis=-1)
            cols = mx.concatenate([ids, cols], axis=-1)
        k2 = min(n_blocks, k * cache.margin_k) if S == 1 and cache.margin_k > 1 else k
        order = mx.argsort(-scores, axis=-1) if sort else None
        if k2 > k:
            cache.margin = mx.take_along_axis(cols, order[..., :k2] if sort else mx.argpartition(-scores, k2 - 1, axis=-1)[..., :k2], axis=-1)
        top = order[..., :k] if sort else mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
        best = mx.take_along_axis(scores, top, axis=-1)
        ids = mx.take_along_axis(cols, top, axis=-1)
        if S > 16:
            mx.eval(best, ids)
    ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
    tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
    picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
    valid = mx.repeat(picked, r, axis=-1) & (tok <= mx.arange(kv_len - S, kv_len)[:, None])
    return mx.minimum(tok, kv_len - 1), valid


L.QSAIndexer.__call__ = _index


def make_cache(model, max_tokens=1 << 20, directory=None, slim=True, pool_blocks=None, pool_gib=1.25, direct=sys.platform == "darwin", prefetch=False, hist_prefetch=True, margin=2, pool_weights=None):
    _lib()
    caches = model.make_cache()
    full = [i for i, layer in enumerate(model.layers) if layer.layer_type == "full_attention"]
    if pool_blocks is None:
        a = model.layers[full[0]].self_attn
        blk = a.indexer.compress_ratio * 2 * a.n_kv_heads * a.head_dim * 2
        cap = AUTO_CAP_GIB if pool_gib == "auto" else pool_gib
        pool_blocks = max(4096, int(cap * 2**30 / len(full) / blk))
        pool_blocks = min(pool_blocks, max(4096, -(-max_tokens // a.indexer.compress_ratio)))
    for j, i in enumerate(full):
        n = max(4096, int(pool_blocks * len(full) * pool_weights[j] / sum(pool_weights))) if pool_weights else pool_blocks
        caches[i] = CacheList(DiskKV(max_tokens, directory, n, model.layers[i].self_attn.indexer.compress_ratio, direct),
                              SlimIdx() if slim else KVCache())
    queue = []
    for i in full:
        caches[i][0].queue = queue
        caches[i][0].hist_prefetch = hist_prefetch
        if slim:
            caches[i][1].margin_k = margin
    if prefetch and slim:
        for i, j in zip(full, full[1:]):
            caches[i][0].next = (model.layers[j].self_attn, caches[j])
    return caches


def close(caches):
    for c in caches:
        if isinstance(c, CacheList) and isinstance(c[0], DiskKV):
            c[0].close()


def stats(caches):
    kvs = [c[0] for c in caches if isinstance(c, CacheList) and isinstance(c[0], DiskKV)]
    t = {k: sum(kv.stats[k] for kv in kvs) for k in kvs[0].stats} if kvs else {}
    return {"decode_churn": round(t["decode_new"] / t["decode_total"], 4) if t.get("decode_total") else None,
            "prefill_union_frac": round(t["prefill_frac_sum"] / t["prefill_chunks"], 4) if t.get("prefill_chunks") else None,
            "sync_miss_rate": round(t["sync_miss"] / (t["sync_hit"] + t["sync_miss"]), 4) if t.get("sync_hit", 0) + t.get("sync_miss", 0) else None,
            "prefetched_blocks": t.get("prefetched", 0),
            "disk_read_gib": round(sum(kv.bytes_read for kv in kvs) / 2**30, 2),
            **{k: round(t[k], 2) for k in ("t_sync", "t_ensure", "t_wait", "t_read") if k in t}}


_stock_keep_last = L._keep_last


def _keep_last(x, *, n, lengths):
    out = _stock_keep_last(x, n=n, lengths=lengths)
    if x.shape[1] > 256:
        out = mx.zeros_like(out) + out
        mx.eval(out)
    return out


L._keep_last = _keep_last
