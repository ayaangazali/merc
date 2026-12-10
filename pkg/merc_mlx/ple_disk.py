import fcntl
import glob
import json
import os
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_NP = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8}
_MX = {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}
ONE = [True]
COLD = [False]
_COLD = {}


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


_FILES = {}


def _mm(entry):
    f, off, dt, shape = entry
    if f not in _FILES:
        _FILES[f] = np.memmap(f, dtype=np.uint8, mode="r")
    n = int(np.prod(shape)) * np.dtype(_NP[dt]).itemsize
    a = _FILES[f][off : off + n].view(_NP[dt]).reshape(tuple(shape))
    a.offset = off
    return a, dt


class _Sharded:
    def __init__(self, shards, start, size):
        self.shards, self.start, self.rows = shards, start, shards[0].shape[0]
        self.shape, self.dtype = (size,) + shards[0].shape[1:], shards[0].dtype

    def __getitem__(self, i):
        s, r = np.divmod(np.asarray(i) + self.start, self.rows)
        out = np.empty(s.shape + self.shape[1:], self.dtype)
        for k in np.unique(s):
            out[s == k] = self.shards[k][r[s == k]]
        return out


class DiskEmbedding(nn.Module):
    def __init__(self, w, s, b, group_size, bits):
        super().__init__()
        self._src = [w, s, b]
        self._q = (group_size, bits)

    def __call__(self, idx):
        (w, _), (s, sdt), (b, bdt) = self._src
        i = np.array(idx).reshape(-1)
        rows = lambda a, dt: mx.array(_rows(a, i)).view(_MX[dt]) if dt == "BF16" else mx.array(_rows(a, i))
        out = mx.dequantize(mx.array(_rows(w, i)), rows(s, sdt), rows(b, bdt), group_size=self._q[0], bits=self._q[1])
        return out.reshape(*idx.shape, -1)


def _rows(a, i):
    if not COLD[0]:
        return a[i]
    fd = _COLD[(a.filename, a.offset)]
    rb = a.strides[0]
    out = np.empty((len(i),) + a.shape[1:], a.dtype)
    buf = memoryview(out).cast("B")
    for j, r in enumerate(i.tolist()):
        if os.preadv(fd, [buf[j * rb : (j + 1) * rb]], r * rb) != rb:
            raise OSError("short PLE read")
    return out


def cold_copy(model, directory):
    os.makedirs(directory, exist_ok=True)
    for layer in model.layers:
        ple = getattr(layer, "ple", None)
        for t in ple.ple_embedding._tables if ple is not None else ():
            for a, _ in t._src:
                key = (a.filename, a.offset)
                dst = os.path.join(directory, f"{os.path.basename(a.filename)}.{a.offset}.bin")
                n = a.strides[0] * a.shape[0]
                if not os.path.exists(dst) or os.path.getsize(dst) != n:
                    src = os.open(a.filename, os.O_RDONLY)
                    out = os.open(dst + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                    fcntl.fcntl(src, 48, 1)
                    fcntl.fcntl(out, 48, 1)
                    done = 0
                    while done < n:
                        chunk = os.pread(src, min(64 << 20, n - done), a.offset + done)
                        os.write(out, chunk)
                        done += len(chunk)
                    os.close(src)
                    os.close(out)
                    os.rename(dst + ".new", dst)
                fd = os.open(dst, os.O_RDONLY)
                fcntl.fcntl(fd, 48, 1)
                _COLD[key] = fd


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
        base = next((b + f"model.layers.{li}.ple.ple_embedding.ngram_embedding" for b in ("", "language_model.")
                     if any(f"{b}model.layers.{li}.ple.ple_embedding.ngram_embedding.{x}.weight" in t for x in ("0", "shards.0"))), None)
        if base is None:
            raise ValueError(f"layer {li}: no n-gram embedding in the checkpoint")
        sizes = ple.ple_embedding.head_vocab_sizes
        for h, emb in enumerate(tables):
            if not isinstance(emb, nn.QuantizedEmbedding):
                raise ValueError(f"{base}.{h}: expected a quantized embedding in the checkpoint")
            if f"{base}.{h}.weight" in t:
                src = [_mm(t[f"{base}.{h}.{n}"]) for n in ("weight", "scales", "biases")]
            else:
                n_sh = sum(k.startswith(f"{base}.shards.") and k.endswith(".weight") for k in t)
                src = []
                for n in ("weight", "scales", "biases"):
                    sh = [_mm(t[f"{base}.shards.{i}.{n}"]) for i in range(n_sh)]
                    src.append((_Sharded([a for a, _ in sh], sum(sizes[:h]), sizes[h]), sh[0][1]))
            tables[h] = DiskEmbedding(*src, emb.group_size, emb.bits)
            moved += 1
        ple.ple_embedding = OneSync(ple.ple_embedding)
    return moved
