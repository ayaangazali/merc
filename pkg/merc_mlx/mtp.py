import copy
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp import layers as L


class MTP(nn.Module):
    def __init__(self, args):
        super().__init__()
        a = copy.copy(args)
        a.layer_types, a.ple_layer_ids = ["full_attention"], []
        self.hc, self.d = args.hc_count, args.hidden_size
        self.pre_fc_norm_embedding = L.RMSNorm(self.d, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = L.RMSNorm(self.hc * self.d, eps=args.rms_norm_eps)
        self.fc_embedding = nn.Linear(self.d, self.d, bias=False)
        self.fc_hidden = nn.Linear(self.d, self.d, bias=False)
        self.layer = L.DecoderLayer(a, layer_idx=0)
        self.mixer = L.GatedResidual(a, use_combine=False)

    def __call__(self, h, emb, cache):
        B, S, _ = h.shape
        e = self.fc_embedding(self.pre_fc_norm_embedding(emb))
        x = self.fc_hidden(self.pre_fc_norm_hidden(h).reshape(B, S, self.hc, self.d))
        x = (e[..., None, :] + x).reshape(B, S, -1)
        return self.layer(x, mask=create_attention_mask(x, cache[0]), conv_mask=None, cache=cache, ids=None)


class _Tap(nn.Module):
    def __init__(self, inner, fn):
        super().__init__()
        self.inner = inner
        self.fn = fn

    def __call__(self, h):
        self.fn(h)
        return self.inner(h)


class Drafter:
    def __init__(self, model, head, prompt, window=32768):
        self.model, self.head, self.window = model, head, window
        self.mixer = model.model.hyper_connection_mixer
        self.cache = CacheList(KVCache(), KVCache())
        self.reset(prompt, 0, None)

    def reset(self, prompt, seen, pend):
        self.prompt, self.seen, self.pend, self.prev = list(prompt), seen, pend, None

    def attach(self, on):
        self.model.model.hyper_connection_mixer = _Tap(self.mixer, self._on_h) if on else self.mixer

    def _logits(self, x):
        return self.model.lm_head(self.head.mixer(x))

    def _feed(self, h, toks):
        return self.head(h, self.model.model.embed_tokens(mx.array([toks])), self.cache)

    def _on_h(self, h):
        if self.prev is not None:
            self.pend = h
            return
        if self.seen + h.shape[1] < len(self.prompt) - self.window:
            self.seen += h.shape[1]
            return
        nxt = self.prompt[self.seen + 1 : self.seen + h.shape[1] + 1]
        if nxt:
            mx.eval(self._feed(h[:, : len(nxt)], nxt))
        self.pend = h[:, len(nxt) :]
        self.seen += h.shape[1]

    def draft_lazy(self, out, k):
        new = out[self.prev or 0 :]
        self.prev = len(out)
        x = self._feed(self.pend[:, : len(new)], new)[:, -1:]
        d = [mx.argmax(self._logits(x)[0, -1])]
        for _ in range(k - 1):
            x = self.head(x, self.model.model.embed_tokens(d[-1].reshape(1, 1)), self.cache)
            d.append(mx.argmax(self._logits(x)[0, -1]))
        self.cache.trim(k - 1)
        return mx.stack(d).astype(mx.int32)

    def __call__(self, out, k):
        new = out[self.prev or 0 :]
        self.prev = len(out)
        x = self._feed(self.pend[:, : len(new)], new)[:, -1:]
        d = [mx.argmax(self._logits(x)[0, -1]).item()]
        for _ in range(k - 1):
            x = self._feed(x, d[-1:])
            d.append(mx.argmax(self._logits(x)[0, -1]).item())
        self.cache.trim(k - 1)
        return d
