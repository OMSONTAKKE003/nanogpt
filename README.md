# nanoGPT – LLaMA architecture on tiny_shakespeare

Char-level, LLaMA-style decoder: RMSNorm, RoPE, SwiGLU.

```bash
uv run prepare.py          # download + tokenize -> data/
uv run train.py            # train with config.py defaults
uv run sample.py --start="ROMEO:" --num_tokens=500
```

## Config
Edit `config.py`, or override any field from the CLI:

```bash
uv run train.py --n_layer=12 --out_dir=out_deep              # depth
uv run train.py --norm_type=postnorm --out_dir=out_post      # post-norm
uv run train.py --n_kv_head=2                                # grouped-query attention
```

| `norm_type` | block |
|---|---|
| `prenorm` (LLaMA default) | `x = x + f(RMSNorm(x))`, plus final RMSNorm |
| `postnorm` (original Transformer) | `x = RMSNorm(x + f(x))`, no final norm |
