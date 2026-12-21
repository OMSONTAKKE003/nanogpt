"""
Supervised Fine-Tuning (SFT) with prompt loss masking (-100) from a pretrained checkpoint.

Usage:
    uv run python -u sft.py --wandb=true --wandb_run_name=llama-12L-linux-sft
    uv run python -u sft.py --batch_size=32 --grad_accum_steps=1 --out_dir=/content/drive/MyDrive/nanogpt_sft
"""
import argparse
import dataclasses
import math
import os
import random
import time
from contextlib import nullcontext

import tiktoken
import torch

from config import ModelConfig
from model import LLaMA


def make_batch(examples, eot_id, device, device_type):
    """Build (x, y) tensors with targets=-100 on prompt tokens and padding."""
    xs, ys = [], []
    for p_ids, a_ids in examples:
        tokens = p_ids + a_ids
        xs.append(tokens[:-1])
        ys.append([-100] * (len(p_ids) - 1) + a_ids)

    max_len = max(len(s) for s in xs)
    x = torch.full((len(xs), max_len), eot_id, dtype=torch.long)
    y = torch.full((len(ys), max_len), -100, dtype=torch.long)
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        x[i, : len(xi)] = torch.tensor(xi, dtype=torch.long)
        y[i, : len(yi)] = torch.tensor(yi, dtype=torch.long)

    if device_type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init_from", default="out_linux_bpe/ckpt.pt")
    p.add_argument("--data_dir", default="data_linux_sft")
    p.add_argument("--out_dir", default="out_linux_sft")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--wandb", type=lambda s: s.lower() in ("1", "true", "yes"), default=False)
    p.add_argument("--wandb_project", default="nanogpt")
    p.add_argument("--wandb_run_name", default="llama-12L-linux-sft")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device_type = "cuda" if "cuda" in device else device
    dtype_str = "bfloat16" if (device_type == "cuda" and torch.cuda.is_bf16_supported()) else (
        "float16" if device_type == "cuda" else "float32")
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_str]
    ctx = nullcontext() if device_type != "cuda" else torch.autocast(device_type, dtype=ptdtype)
    scaler = torch.amp.GradScaler(enabled=(dtype_str == "float16"))
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    # ---- load pretrained checkpoint ----
    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = LLaMA(mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"loaded {args.init_from} (iter {ckpt.get('iter')}, val_loss {ckpt.get('val_loss', 0):.4f})")
    print(f"model: {mcfg.n_layer}L, {model.num_params() / 1e6:.2f}M params | {device} ({dtype_str})")

    # ---- load SFT dataset ----
    train_data = torch.load(os.path.join(args.data_dir, "train.pt"), weights_only=False)
    val_data = torch.load(os.path.join(args.data_dir, "val.pt"), weights_only=False)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    eff_bs = args.batch_size * args.grad_accum_steps
    steps_per_epoch = len(train_data) // eff_bs
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(0.05 * total_steps))
    print(f"SFT data: train={len(train_data):,} | val={len(val_data):,} | "
          f"eff_batch={eff_bs} | {total_steps} steps ({args.epochs} epochs)")

    optimizer = model.configure_optimizer(args.learning_rate, args.weight_decay, (0.9, 0.95), device_type)

    def get_lr(step):
        if step < warmup_steps:
            return args.learning_rate * (step + 1) / warmup_steps
        ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * min(ratio, 1.0)))
        return args.min_lr + coeff * (args.learning_rate - args.min_lr)

    @torch.no_grad()
    def eval_val(max_batches=40):
        model.eval()
        losses = []
        for i in range(0, min(len(val_data), max_batches * args.batch_size), args.batch_size):
            batch = val_data[i : i + args.batch_size]
            if not batch:
                break
            x, y = make_batch(batch, eot, device, device_type)
            with ctx:
                _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / max(1, len(losses))

    os.makedirs(args.out_dir, exist_ok=True)
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.wandb_run_name or None,
                         config={**dataclasses.asdict(mcfg), **vars(args)})

    best_val = eval_val()
    print(f"step 0: val {best_val:.4f}")
    if run:
        run.log({"sft/val_loss": best_val}, step=0)

    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        rng.shuffle(train_data)
        for i in range(0, steps_per_epoch * eff_bs, eff_bs):
            step += 1
            lr = get_lr(step)
            for g in optimizer.param_groups:
                g["lr"] = lr

            loss_accum = 0.0
            for a in range(args.grad_accum_steps):
                start = i + a * args.batch_size
                x, y = make_batch(train_data[start : start + args.batch_size], eot, device, device_type)
                with ctx:
                    _, loss = model(x, y)
                    loss = loss / args.grad_accum_steps
                loss_accum += loss.item()
                scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip if args.grad_clip > 0 else float("inf"))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            if step % args.log_interval == 0:
                dt = time.time() - t0
                t0 = time.time()
                print(f"epoch {epoch + 1} | step {step}/{total_steps}: loss {loss_accum:.4f} | "
                      f"lr {lr:.2e} | {dt * 1000 / args.log_interval:.0f} ms/step")
                if run:
                    run.log({"sft/train_loss": loss_accum, "lr": lr, "grad_norm": grad_norm.item()}, step=step)

            if step % args.eval_interval == 0 or step == total_steps:
                val_loss = eval_val()
                print(f"step {step}: val {val_loss:.4f}")
                if run:
                    run.log({"sft/val_loss": val_loss}, step=step)
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save({
                        "model": model.state_dict(),
                        "model_config": dataclasses.asdict(mcfg),
                        "sft_args": vars(args),
                        "iter": step,
                        "val_loss": best_val,
                    }, os.path.join(args.out_dir, "ckpt.pt"))

    print(f"done. best val loss {best_val:.4f}, checkpoint at {args.out_dir}/ckpt.pt")
    if run:
        run.finish()


if __name__ == "__main__":
    main()
