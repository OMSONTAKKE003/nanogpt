"""
Prepare a BPE-tokenized Linux kernel C source dataset in data_linux_bpe/.

Uses a sparse, shallow git clone of torvalds/linux and GPT-2 BPE (tiktoken,
vocab_size=50257) so it works with train.py and sample.py out of the box.

Usage:
    uv run prepare_linux.py
    uv run prepare_linux.py --max_mb 250 --out_dir data_linux_bpe
"""
import argparse
import os
import pickle
import random
import subprocess

import numpy as np
import tiktoken

REPO_URL = "https://github.com/torvalds/linux.git"
DEFAULT_SUBDIRS = [
    "kernel", "mm", "fs", "net", "include", "lib", "ipc", "crypto", "block",
    "security", "drivers/base", "drivers/net", "drivers/gpu", "drivers/usb",
    "drivers/pci", "drivers/scsi", "drivers/char", "sound/core",
]


def fetch_linux(src_dir: str, subdirs: list[str]):
    if not os.path.exists(os.path.join(src_dir, ".git")):
        print(f"cloning {REPO_URL} (sparse, depth=1) into {src_dir} ...")
        subprocess.run(
            ["git", "clone", "--depth=1", "--filter=blob:none", "--sparse", REPO_URL, src_dir],
            check=True,
        )
    print(f"checking out {len(subdirs)} subdirs ...")
    subprocess.run(["git", "-C", src_dir, "sparse-checkout", "set", *subdirs], check=True)


def list_source_files(src_dir: str, subdirs: list[str], seed: int) -> list[str]:
    paths = []
    for sub in subdirs:
        root_dir = os.path.join(src_dir, sub)
        if not os.path.isdir(root_dir):
            continue
        for dirpath, _, filenames in os.walk(root_dir):
            for fn in filenames:
                if fn.endswith((".c", ".h")):
                    paths.append(os.path.join(dirpath, fn))
    paths.sort()
    random.Random(seed).shuffle(paths)
    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data_linux_bpe")
    p.add_argument("--src_dir", default="/tmp/linux-src")
    p.add_argument("--subdirs", nargs="+", default=DEFAULT_SUBDIRS)
    p.add_argument("--max_mb", type=float, default=250.0, help="target raw source size in MB")
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    fetch_linux(args.src_dir, args.subdirs)
    paths = list_source_files(args.src_dir, args.subdirs, args.seed)
    assert paths, "no source files found"

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    max_bytes = int(args.max_mb * 1e6)

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")

    # Select files up to max_bytes first so we can split cleanly by file
    selected = []
    total_bytes = 0
    for path in paths:
        try:
            sz = os.path.getsize(path)
        except OSError:
            continue
        if total_bytes + sz > max_bytes and selected:
            break
        selected.append(path)
        total_bytes += sz

    n_val = max(1, int(len(selected) * args.val_frac))
    splits = {"val": (val_path, selected[:n_val]), "train": (train_path, selected[n_val:])}
    counts = {}

    for name, (bin_path, file_list) in splits.items():
        n_toks = 0
        with open(bin_path, "wb") as out_f:
            for idx, path in enumerate(file_list, 1):
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        code = f.read()
                except OSError:
                    continue
                rel = os.path.relpath(path, args.src_dir)
                block = f"/* {rel} */\n{code}\n"
                ids = enc.encode_ordinary(block)
                ids.append(eot)
                arr = np.asarray(ids, dtype=np.uint16)
                out_f.write(arr.tobytes())
                n_toks += len(arr)
                if idx % 1000 == 0:
                    print(f"  [{name}] {idx:,}/{len(file_list):,} files -> {n_toks / 1e6:.2f}M tokens")
        counts[name] = n_toks
        print(f"wrote {bin_path}: {n_toks:,} tokens ({os.path.getsize(bin_path) / 1e6:.1f} MB)")

    with open(os.path.join(args.out_dir, "meta.pkl"), "wb") as f:
        pickle.dump({"tokenizer": "gpt2", "vocab_size": enc.n_vocab}, f)

    print(f"done: {len(selected):,} files (~{total_bytes / 1e6:.1f} MB raw) | "
          f"vocab={enc.n_vocab} | train={counts['train']:,} | val={counts['val']:,}")


if __name__ == "__main__":
    main()
