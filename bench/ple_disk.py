import glob
import json
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_NP = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8}
_MX = {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}
ONE = [True]


def _tensors(path):
    out = {}
    for f in sorted(glob.glob(path + "/*.safetensors")):
        with open(f, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            meta = json.loads(h.read(n))
        for k, v in meta.items():
            if k != "__metadata__":
                out[k] = (f, 8 + n + v["data_offsets"][0], v["dtype"], v["shape"])
    return out


def _mm(entry):
    f, off, dt, shape = entry
    return np.memmap(f, dtype=_NP[dt], mode="r", offset=off, shape=tuple(shape)), dt


class DiskEmbedding(nn.Module):
    def __init__(self, w, s, b, group_size, bits):
        super().__init__()
        self._src = [w, s, b]
        self._q = (group_size, bits)

    def __call__(self, idx):
        (w, _), (s, sdt), (b, bdt) = self._src
        i = np.array(idx).reshape(-1)
        rows = lambda a, dt: mx.array(a[i]).view(_MX[dt]) if dt == "BF16" else mx.array(a[i])
        out = mx.dequantize(mx.array(w[i]), rows(s, sdt), rows(b, bdt), group_size=self._q[0], bits=self._q[1])
        return out.reshape(*idx.shape, -1)


class OneSync(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.eos_token_id = inner.eos_token_id
        self._tables = inner.ngram_embedding
        inner.ngram_embedding = [lambda x: x[..., None]] * len(self._tables)

    def __call__(self, ids, cache=None):
        rows = self.inner(ids, cache)
        if ONE[0]:
            rows = np.array(rows)
        return mx.concatenate([t(rows[..., h]) for h, t in enumerate(self._tables)], axis=-1)


def offload(model, path):
    t = _tensors(path)
    moved = 0
    for li, layer in enumerate(model.layers):
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        tables = ple.ple_embedding.ngram_embedding
        for h, emb in enumerate(tables):
            p = f"model.layers.{li}.ple.ple_embedding.ngram_embedding.{h}"
            if not isinstance(emb, nn.QuantizedEmbedding) or p + ".weight" not in t:
                raise ValueError(f"{p}: expected a quantized embedding in the checkpoint")
            tables[h] = DiskEmbedding(_mm(t[p + ".weight"]), _mm(t[p + ".scales"]), _mm(t[p + ".biases"]), emb.group_size, emb.bits)
            moved += 1
        ple.ple_embedding = OneSync(ple.ple_embedding)
    return moved
