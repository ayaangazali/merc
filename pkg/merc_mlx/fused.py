import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
from mlx_lm.models.qwen4_exp import layers as L

from merc_mlx import spec, ssdkv

ON = set()
VERIFY = [False]


def _mode(a):
    s = {x.shape[1] for x in a if isinstance(x, mx.array) and x.ndim >= 3}
    if s <= {1}:
        return ""
    if VERIFY[0] and ssdkv.VERIFY == "bexact" and max(s) <= 16:
        return "bexact"
    return None


def _patch_cls(cls, name):
    orig = cls.__call__

    def call(self, *a, **k):
        m = _mode(list(a) + list(k.values()))
        if name not in ON or m is None or not all(isinstance(v, mx.array) for v in k.values()):
            return orig(self, *a, **k)
        key = (len(a), tuple(k), m)
        fs = getattr(self, "_fz_" + name, None)
        if fs is None:
            fs = {}
            object.__setattr__(self, "_fz_" + name, fs)
        f = fs.get(key)
        if f is None:
            na, names, _ = key
            f = fs[key] = mx.compile(lambda *v: orig(self, *v[:na], **dict(zip(names, v[na:]))))
        return f(*a, *k.values())

    cls.__call__ = call


def _patch_fn(mod, attr, name):
    orig = getattr(mod, attr)
    cache = {}

    def call(*a, **k):
        m = _mode(a)
        if name not in ON or m is None:
            return orig(*a, **k)
        key = (tuple(sorted(k.items())), m)
        f = cache.get(key)
        if f is None:
            f = cache[key] = mx.compile(lambda *x: orig(*x, **k))
        return f(*a)

    setattr(mod, attr, call)


_patch_cls(L.GatedResidual, "gr")
_patch_cls(L.SparseMoeBlock, "moe")
_patch_cls(L.RMSNorm, "norm")
_patch_cls(L.RMSNormGated, "rmsg")
_patch_fn(L, "_inject", "inject")
_patch_fn(L, "normalize_qk", "nqk")





class LazyStates:
    def __init__(self, q, k, v, a, b, A_log, dt_bias, state0):
        self.args = (q, k, v, a, b, A_log, dt_bias)
        self.state0 = state0
        self.n = q.shape[1]
        self.last = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        i = range(self.n)[i]
        if i == self.n - 1 and self.last is not None:
            return self.last
        q, k, v, a, b, A_log, dt_bias = self.args
        _, st = gated_delta_update(q[:, : i + 1], k[:, : i + 1], v[:, : i + 1], a=a[:, : i + 1], b=b[:, : i + 1], A_log=A_log, dt_bias=dt_bias, state=self.state0)
        return st


def gdn_batched(self, x, mask=None, cache=None):
    if ssdkv.VERIFY not in spec.STEP or x.shape[1] == 1 or cache is None or mask is not None:
        return spec._gdn_steps(self, x, mask, cache)
    B, S, _ = x.shape
    mixed_qkv = self.in_proj_qkv(x)
    z = self.in_proj_z(x).reshape(B, S, self.n_v, self.dv)
    b = self.in_proj_b(x)
    a = self.in_proj_a(x)
    n_keep = self.conv_kernel_size - 1
    conv_state = cache[0] if cache[0] is not None else mx.zeros((B, n_keep, self.conv_dim), dtype=x.dtype)
    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    win = mx.stack([conv_input[0, i : i + n_keep + 1] for i in range(S)])
    conv_out = nn.silu(self.conv1d(win)).reshape(B, S, -1)
    q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
    q = q.reshape(B, S, self.n_k, self.dk)
    k = k.reshape(B, S, self.n_k, self.dk)
    v = v.reshape(B, S, self.n_v, self.dv)
    q, k = normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)
    state0 = cache[1]
    out, state = gated_delta_update(q, k, v, a=a, b=b, A_log=self.A_log, dt_bias=self.dt_bias, state=state0, mask=None, use_kernel=True)
    conv_hist = [conv_input[:, i + 1 : i + 1 + n_keep] for i in range(S)]
    lazy = LazyStates(q, k, v, a, b, self.A_log, self.dt_bias, state0)
    lazy.last = state
    cache[0] = conv_hist[-1]
    cache[1] = state
    cache.advance(S)
    cache.steps = {**getattr(cache, "steps", {}), 0: conv_hist, 1: lazy}
    return self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))




def install(turbo=False):
    ON.clear()
    if turbo:
        ON.update(("gr", "moe", "inject", "rmsg", "nqk"))
        VERIFY[0] = True
        ssdkv.BATN[0] = True
        L.GatedDeltaNet.__call__ = gdn_batched
    else:
        ON.update(("gr", "moe", "inject"))
