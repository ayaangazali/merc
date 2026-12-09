import ctypes
import mmap
import os
import tempfile

import mlx.core as mx
import numpy as np
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp import layers as L

_put = mx.fast.metal_kernel(
    name="mmapkv_put",
    input_names=["kd", "vd", "k", "v", "idx", "meta"],
    output_names=["out"],
    source="""
    uint i = thread_position_in_grid.x;
    if (i < meta[3]) out[i] = idx[i];
    if (i < meta[4]) {
        uint dst = (i / meta[1]) * meta[2] + meta[0] + i % meta[1];
        ((device T*)kd)[dst] = k[i];
        ((device T*)vd)[dst] = v[i];
    }
""",
)


class MmapKV:
    def __init__(self, max_tokens, directory=None):
        self.offset = 0
        self.max_tokens = max_tokens
        self.directory = directory
        self.keys = self.values = self.done = self.mm = None

    def _open(self, k):
        _, H, _, D = k.shape
        T = self.max_tokens
        n = -(-2 * H * T * D * k.dtype.size // mmap.PAGESIZE) * mmap.PAGESIZE
        fd, self.path = tempfile.mkstemp(prefix="qwen4kv-mmap-", suffix=".bin", dir=self.directory)
        os.ftruncate(fd, n)
        self.mm = mmap.mmap(fd, n, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        self.host = np.frombuffer(self.mm, np.uint8)
        raw = mx.asarray(self.host, copy=False)
        h = H * T * D * k.dtype.size
        self.keys, self.values = (raw[o : o + h].view(k.dtype).reshape(1, H, T, D) for o in (0, h))
        mx.eval(self.keys, self.values)

    def put(self, k, v, idx):
        if self.keys is None:
            self._open(k)
        _, H, S, D = k.shape
        if self.offset + S > self.max_tokens:
            raise ValueError(f"context over max_tokens={self.max_tokens}")
        meta = mx.array([self.offset * D, S * D, self.max_tokens * D, idx.size, H * S * D], mx.uint32)
        self.offset += S
        self.done = _put(inputs=[self.keys, self.values, k, v, idx, meta], template=[("T", k.dtype)],
                         grid=(max(idx.size, H * S * D), 1, 1), threadgroup=(256, 1, 1),
                         output_shapes=[idx.shape], output_dtypes=[idx.dtype])[0]
        return self.done

    @property
    def state(self):
        return [] if self.done is None else [self.done]

    def close(self):
        self.keys = self.values = self.done = self.host = None
        if self.mm is not None:
            os.unlink(self.path)
            self.mm = None


_stock_call = L.Attention.__call__


def _call(self, x, mask=None, cache=None):
    if cache is None or not isinstance(cache[0], MmapKV):
        return _stock_call(self, x, mask=mask, cache=cache)
    kv, idx_cache = cache[0], cache[1]
    B, S, _ = x.shape
    if B != 1:
        raise ValueError("MmapKV supports batch size 1")
    offset = kv.offset
    q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
    gate = gate.reshape(B, S, -1)
    q = self.q_norm(q).transpose(0, 2, 1, 3)
    k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
    selection = self.indexer(x, idx_cache)
    kv_len = offset + S
    if selection is not None and self.sparse_attention and (S == 1 or kv_len >= self._min_context(q, k, v)):
        tok = kv.put(k, v, selection[0])
        out = self._sparse_attention(q, kv.keys, kv.values, tok, selection[1])
    else:
        pos = kv.put(k, v, mx.arange(kv_len))
        keys, values = mx.take(kv.keys, pos, axis=2), mx.take(kv.values, pos, axis=2)
        if selection is not None:
            mask = L._key_mask(*selection, kv_len)
        out = scaled_dot_product_attention(q, keys, values, cache=None, scale=self.scale, mask=mask)
        if selection is None:
            out = mx.depends(out, (idx_cache.keys, idx_cache.values))
    out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
    return self.o_proj(out * mx.sigmoid(gate))


L.Attention.__call__ = _call


def make_cache(model, max_tokens, directory=None):
    caches = model.make_cache()
    for i, layer in enumerate(model.layers):
        if layer.layer_type == "full_attention":
            caches[i] = CacheList(MmapKV(max_tokens, directory), KVCache())
    return caches


def close(caches):
    for c in caches:
        if isinstance(c, CacheList) and isinstance(c[0], MmapKV):
            c[0].close()


def mapping_stats(caches):
    kvs = [c[0] for c in caches if isinstance(c, CacheList) and isinstance(c[0], MmapKV) and c[0].mm is not None]
    libc = ctypes.CDLL(None)
    res = 0
    for kv in kvs:
        vec = (ctypes.c_char * (kv.mm.size() // mmap.PAGESIZE))()
        libc.mincore(ctypes.c_void_p(kv.host.ctypes.data), ctypes.c_size_t(kv.mm.size()), vec)
        res += sum(1 for c in vec.raw if c & 1) * mmap.PAGESIZE
    return {"mapping_gib": round(sum(kv.mm.size() for kv in kvs) / 2**30, 2), "mapping_resident_gib": round(res / 2**30, 2)}
