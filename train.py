
import dataclasses
import math
import os
import pickle
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

from config import ModelConfig, TrainConfig
from model import LLaMA


def parse_overrides(mcfg, tcfg, argv):
    """Apply --key=value overrides to whichever config owns the key."""
    for arg in argv:
        assert arg.startswith("--") and "=" in arg, f"bad arg {arg!r}, use --key=value"
        key, val = arg[2:].split("=", 1)
        target = next((c for c in (mcfg, tcfg) if hasattr(c, key)), None)
        if target is None:
            raise ValueError(f"unknown config key: {key}")
        typ = type(getattr(target, key))
        if typ is bool:
            val = val.lower() in ("1", "true", "yes")
        else:
            val = typ(val)
        setattr(target, key, val)
        print(f"override: {key} = {val!r}")


def main():
    mcfg, tcfg = ModelConfig(), TrainConfig()
    parse_overrides(mcfg, tcfg, sys.argv[1:])

    # ---- device / precision ----
    if tcfg.device == "auto":
        tcfg.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    device_type = "cuda" if "cuda" in tcfg.device else tcfg.device
    if tcfg.dtype == "auto":
        tcfg.dtype = ("bfloat16" if device_type == "cuda" and torch.cuda.is_bf16_supported()
                      else "float16" if device_type == "cuda" else "float32")
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[tcfg.dtype]
    ctx = nullcontext() if device_type != "cuda" else torch.autocast(device_type, dtype=ptdtype)
    scaler = torch.amp.GradScaler(enabled=(tcfg.dtype == "float16"))
    torch.manual_seed(tcfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ---- data ----
    with open(os.path.join(tcfg.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    mcfg.vocab_size = meta["vocab_size"]
    if meta.get("tokenizer") == "gpt2":
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        decode = lambda ids: enc.decode(ids)
        start_tok = enc.encode("\n")[0]
    else:
        itos = meta["itos"]
        decode = lambda ids: "".join(itos[i] for i in ids)
        start_tok = 0
    data = {s: np.memmap(os.path.join(tcfg.data_dir, f"{s}.bin"), dtype=np.uint16, mode="r")
            for s in ("train", "val")}

    def get_batch(split):
        d = data[split]
        ix = torch.randint(len(d) - mcfg.block_size - 1, (tcfg.batch_size,))
        x = torch.stack([torch.from_numpy(d[i:i + mcfg.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + mcfg.block_size].astype(np.int64)) for i in ix])
        if device_type == "cuda":
            return x.pin_memory().to(tcfg.device, non_blocking=True), y.pin_memory().to(tcfg.device, non_blocking=True)
        return x.to(tcfg.device), y.to(tcfg.device)

    # ---- model ----
    model = LLaMA(mcfg).to(tcfg.device)
    print(f"model: {mcfg.n_layer} layers, {mcfg.norm_type}, {model.num_params() / 1e6:.2f}M params")
    print(f"device: {tcfg.device} | dtype: {tcfg.dtype}")
    optimizer = model.configure_optimizer(tcfg.learning_rate, tcfg.weight_decay,
                                          (tcfg.beta1, tcfg.beta2), device_type)
    raw_model = model
    if tcfg.compile:
        model = torch.compile(model)

    def get_lr(it):
        if it < tcfg.warmup_iters:
            return tcfg.learning_rate * (it + 1) / tcfg.warmup_iters
        ratio = (it - tcfg.warmup_iters) / max(1, tcfg.max_iters - tcfg.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * min(ratio, 1.0)))
        return tcfg.min_lr + coeff * (tcfg.learning_rate - tcfg.min_lr)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(tcfg.eval_iters)
            for k in range(tcfg.eval_iters):
                x, y = get_batch(split)
                with ctx:
                    _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    def sample(n):
        raw_model.eval()
        idx = torch.full((1, 1), start_tok, dtype=torch.long, device=tcfg.device)
        with ctx:
            out = raw_model.generate(idx, n, temperature=0.8, top_k=50)
        raw_model.train()
        return decode(out[0].tolist())

    # ---- train loop ----
    os.makedirs(tcfg.out_dir, exist_ok=True)
    run = None
    if tcfg.wandb:
        import wandb
        run = wandb.init(project=tcfg.wandb_project, name=tcfg.wandb_run_name or None,
                         config={**dataclasses.asdict(mcfg), **dataclasses.asdict(tcfg)})

    @torch.no_grad()
    def collect_stats(it, layer_grads):
        """Extra no-grad forward pass with diagnostics on; returns a compact wandb log dict."""
        import wandb
        raw_model.eval()
        raw_model.set_capture(True)
        xs, _ = get_batch("train")
        with ctx:
            raw_model(xs, xs)
        log = {}
        ffn_hists, q_hists, k_hists = [], [], []
        for i, layer in enumerate(raw_model.layers):
            a, f = layer.attn.stats, layer.ffn.stats
            log[f"q_norm/L{i}"] = a["q_norm"].item()
            log[f"k_norm/L{i}"] = a["k_norm"].item()
            log[f"ffn_act_rms/L{i}"] = f["rms"].item()
            log[f"grad_norm/L{i}"] = layer_grads[i]
            if "gate_mean" in a:
                log[f"attn_gate/L{i}"] = a["gate_mean"].item()
            q_hists.append(a["q_hist"].numpy())
            k_hists.append(a["k_hist"].numpy())
            ffn_hists.append(f["hist"].numpy())
        log["hist/q_norm"] = wandb.Histogram(np.concatenate(q_hists))
        log["hist/k_norm"] = wandb.Histogram(np.concatenate(k_hists))
        log["hist/ffn_act"] = wandb.Histogram(np.concatenate(ffn_hists))
        log["hist/grad_norm"] = wandb.Histogram(np.array(layer_grads))
        raw_model.set_capture(False)
        raw_model.train()
        return log
    best_val = float("inf")
    x, y = get_batch("train")
    t0 = time.time()
    for it in range(tcfg.max_iters + 1):
        lr = get_lr(it)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % tcfg.eval_interval == 0 or it == tcfg.max_iters:
            losses = estimate_loss()
            print(f"step {it}: train {losses['train']:.4f} | val {losses['val']:.4f}")
            if run:
                run.log({"loss/train_eval": losses["train"], "loss/val": losses["val"]}, step=it)
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({
                    "model": raw_model.state_dict(),
                    "model_config": dataclasses.asdict(mcfg),
                    "train_config": dataclasses.asdict(tcfg),
                    "iter": it, "val_loss": best_val,
                }, os.path.join(tcfg.out_dir, "ckpt.pt"))
            if tcfg.sample_tokens > 0 and it > 0:
                text = sample(tcfg.sample_tokens)
                print("-" * 40 + "\n" + text + "\n" + "-" * 40)
                if run:
                    run.log({"sample": wandb.Html(f"<pre>{text}</pre>")}, step=it)
        if it == tcfg.max_iters:
            break

        for _ in range(tcfg.grad_accum_steps):
            with ctx:
                _, loss = model(x, y)
                loss = loss / tcfg.grad_accum_steps
            x, y = get_batch("train")
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), tcfg.grad_clip if tcfg.grad_clip > 0 else float("inf"))
        want_stats = run is not None and tcfg.stats_interval > 0 and it % tcfg.stats_interval == 0
        layer_grads = None
        if want_stats:
            layer_grads = [
                sum(p.grad.detach().float().pow(2).sum().item()
                    for p in layer.parameters() if p.grad is not None) ** 0.5
                for layer in raw_model.layers
            ]
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if it % tcfg.log_interval == 0:
            dt = time.time() - t0
            t0 = time.time()
            print(f"iter {it}: loss {loss.item() * tcfg.grad_accum_steps:.4f} | lr {lr:.2e} | "
                  f"{dt * 1000 / (tcfg.log_interval if it else 1):.0f} ms/iter")
            if run:
                run.log({"loss/train": loss.item() * tcfg.grad_accum_steps, "lr": lr,
                         "grad_norm/total": grad_norm.item()}, step=it)
        if want_stats:
            run.log(collect_stats(it, layer_grads), step=it)

    print(f"done. best val loss {best_val:.4f}, checkpoint at {tcfg.out_dir}/ckpt.pt")
    if run:
        run.finish()


if __name__ == "__main__":
    main()
