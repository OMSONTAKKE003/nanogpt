
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def precompute_rope(head_dim: int, seq_len: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, inv_freq)            # (T, hd/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, hd); rotate consecutive pairs (x0,x1),(x2,x3),...
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        assert cfg.n_head % cfg.n_kv_head == 0
        self.n_head, self.n_kv_head = cfg.n_head, cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.wq = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.wg = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False) if cfg.gated_attn else None
        self.wo = nn.Linear(cfg.n_head * self.head_dim, cfg.n_embd, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # causal mask: position i may only attend to positions <= i
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)
        self.capture = False   # when True, forward() stores diagnostics in self.stats
        self.stats = {}

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.n_kv_head != self.n_head:
            rep = self.n_head // self.n_kv_head
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        # plain attention: softmax(Q K^T / sqrt(d)) V
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # (B, H, T, T)
        att = att.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        if self.capture:
            self._capture_logits(att, q, k, rep if self.n_kv_head != self.n_head else 1, T)
        att = F.softmax(att.float(), dim=-1).type_as(q)
        att = self.attn_drop(att)
        y = att @ v                                                          # (B, H, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        if self.wg is not None:
            g = torch.sigmoid(self.wg(x))
            if self.capture:
                with torch.no_grad():
                    gf = g.detach().float()
                    self.stats["gate_mean"] = gf.mean()
                    self.stats["gate_std"] = gf.std()
                    self.stats["gate_frac_low"] = (gf < 0.1).float().mean()
            y = y * g
        return self.resid_drop(self.wo(y))

    @torch.no_grad()
    def _capture_logits(self, att, q, k, rep, T):
        # L2 norms of q and k vectors (mean scalar + subsampled values for histogram)
        qn = q.float().norm(dim=-1)
        k_kv = k[:, ::rep] if rep > 1 else k
        kn = k_kv.float().norm(dim=-1)
        self.stats["q_norm"] = qn.mean()
        self.stats["k_norm"] = kn.mean()
        self.stats["q_hist"] = qn.flatten()[::max(1, qn.numel() // 10_000)].cpu()
        self.stats["k_hist"] = kn.flatten()[::max(1, kn.numel() // 10_000)].cpu()

    @torch.no_grad()
    def _capture_probs(self, p):
        p = p.float()
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)                        
        self.stats["entropy"] = ent.mean(dim=(0, 2))                              
        self.stats["attn_map"] = p[0].cpu()                                       


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(2 * (4 * cfg.n_embd) / 3 * cfg.ffn_dim_multiplier)
        m = cfg.ffn_multiple_of
        hidden = m * ((hidden + m - 1) // m)
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=False)  # gate
        self.w3 = nn.Linear(cfg.n_embd, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, cfg.n_embd, bias=False)  # down
        self.drop = nn.Dropout(cfg.dropout)
        self.capture = False
        self.stats = {}

    def forward(self, x):
        h = F.silu(self.w1(x)) * self.w3(x)
        if self.capture:
            with torch.no_grad():
                hf = h.detach().float()
                self.stats = {
                    "rms": hf.pow(2).mean().sqrt(),
                    "hist": hf.flatten()[::max(1, hf.numel() // 10_000)].cpu(),
                }
        return self.drop(self.w2(h))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.norm_type in ("prenorm", "postnorm"), cfg.norm_type
        self.prenorm = cfg.norm_type == "prenorm"
        self.attn_norm = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        if self.prenorm:
            # x + f(norm(x))
            x = x + self.attn(self.attn_norm(x), cos, sin)
            x = x + self.ffn(self.ffn_norm(x))
        else:
            # norm(x + f(x))
            x = self.attn_norm(x + self.attn(x, cos, sin))
            x = self.ffn_norm(x + self.ffn(x))
        return x


class LLaMA(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        # Final norm only makes sense for pre-norm (post-norm output is already normalized)
        self.norm = RMSNorm(cfg.n_embd, cfg.norm_eps) if cfg.norm_type == "prenorm" else nn.Identity()
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # scaled init for residual output projections (GPT-2 style)
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def set_capture(self, on: bool):
        for layer in self.layers:
            layer.attn.capture = layer.ffn.capture = on
            if not on:
                layer.attn.stats, layer.ffn.stats = {}, {}

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size
        x = self.drop(self.tok_emb(idx))
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.norm(x)
        if targets is None:
            return self.lm_head(x[:, [-1], :]), None
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizer(self, lr, weight_decay, betas, device_type):
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=device_type == "cuda")

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        return idx
