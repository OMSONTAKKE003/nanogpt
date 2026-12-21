"""
Interactive chat with the SFT-tuned Linux kernel C coding bot.

Usage:
    uv run chat.py
    uv run chat.py --ckpt out_linux_sft/ckpt.pt --prompt "Return the maximum of two integers."
"""
import argparse

import tiktoken
import torch
import torch.nn.functional as F

from config import ModelConfig
from model import LLaMA


@torch.no_grad()
def generate_reply(model, prompt_ids, eot_id, max_new_tokens=256, temperature=0.7, top_k=40, device="cuda"):
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out_ids = []
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-6)
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1)
        tok = nxt.item()
        if tok == eot_id:
            break
        out_ids.append(tok)
        idx = torch.cat((idx, nxt), dim=1)
    return out_ids


def format_prompt(user_text: str) -> str:
    return (
        "### User:\n"
        "Write the Linux kernel C function for this specification:\n\n"
        f"{user_text.strip()}\n\n"
        "### Assistant:\n"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="out_linux_sft/ckpt.pt")
    p.add_argument("--prompt", default="", help="one-shot prompt (if empty, enters interactive loop)")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    model = LLaMA(ModelConfig(**ckpt["model_config"])).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {args.ckpt} (step {ckpt.get('iter')}, val_loss {ckpt.get('val_loss', 0):.4f})")

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    if args.prompt:
        ids = enc.encode_ordinary(format_prompt(args.prompt))
        reply = generate_reply(model, ids, eot, args.max_new_tokens, args.temperature, args.top_k, args.device)
        print(enc.decode(reply))
        return

    print("Enter a C function specification (Ctrl+C or 'quit' to exit):")
    while True:
        try:
            user_text = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text or user_text.lower() in ("quit", "exit"):
            break
        ids = enc.encode_ordinary(format_prompt(user_text))
        reply = generate_reply(model, ids, eot, args.max_new_tokens, args.temperature, args.top_k, args.device)
        print("\nAssistant>\n" + enc.decode(reply))


if __name__ == "__main__":
    main()
