
import argparse
import os
import pickle

import torch

from config import ModelConfig
from model import LLaMA


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="out")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--start", default="\n")
    p.add_argument("--num_tokens", type=int, default=500)
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpt = torch.load(os.path.join(args.out_dir, "ckpt.pt"), map_location=args.device)
    model = LLaMA(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()
    print(f"loaded iter {ckpt['iter']} (val loss {ckpt['val_loss']:.4f})")

    with open(os.path.join(args.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    if meta.get("tokenizer") == "gpt2":
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda s: enc.encode_ordinary(s)
        decode = lambda ids: enc.decode(ids)
    else:
        stoi, itos = meta["stoi"], meta["itos"]
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda ids: "".join(itos[i] for i in ids)
    idx = torch.tensor([encode(args.start)], dtype=torch.long, device=args.device)
    for _ in range(args.num_samples):
        out = model.generate(idx, args.num_tokens, args.temperature, args.top_k)
        print(decode(out[0].tolist()))
        print("-" * 40)


if __name__ == "__main__":
    main()
