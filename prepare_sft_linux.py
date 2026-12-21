"""
Extract (kernel-doc comment + signature -> C function) SFT pairs from Linux kernel source.

Saves pre-tokenized train/val splits to data_linux_sft/ as PyTorch .pt files
(list of (prompt_ids, answer_ids) tuples) plus a readable preview in preview.txt.

Usage:
    uv run prepare_sft_linux.py
    uv run prepare_sft_linux.py --src_dir /tmp/linux-src --max_tokens 512
"""
import argparse
import os
import random
import re

import tiktoken
import torch

from prepare_linux import DEFAULT_SUBDIRS, fetch_linux

# Match a /** ... */ kernel-doc block followed immediately by a C function header and '{'
KDOC_RE = re.compile(
    r"/\*\*\s*\n(.*?)\*/\s*\n"          # kernel-doc comment
    r"([a-zA-Z_][^;{}#/\n]*(?:\n[^;{}#/\n]*){0,4}?)\s*\{",  # function signature up to '{'
    re.DOTALL,
)


def clean_comment(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*\*\s?", "", line).rstrip()
        lines.append(line)
    # collapse leading/trailing blank lines
    text = "\n".join(lines).strip()
    return text


def extract_body(code: str, open_brace_idx: int) -> str | None:
    """Return substring from '{' through matching '}', skipping strings and comments."""
    n = len(code)
    i = open_brace_idx
    depth = 0
    in_str = None
    in_line_comment = False
    in_block_comment = False

    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if c == "\n":
                in_line_comment = False
        elif in_block_comment:
            if c == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_str:
            if c == "\\":
                i += 1
            elif c == in_str:
                in_str = None
        else:
            if c == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif c == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif c in ('"', "'"):
                in_str = c
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return code[open_brace_idx : i + 1]
        i += 1
    return None


def extract_pairs_from_file(path: str, rng: random.Random, sig_prob: float) -> list[tuple[str, str]]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            code = f.read()
    except OSError:
        return []

    pairs = []
    for m in KDOC_RE.finditer(code):
        comment = clean_comment(m.group(1))
        sig = " ".join(m.group(2).split())
        if len(comment) < 20 or "(" not in sig or ")" not in sig:
            continue
        # skip struct/enum/union definitions that happen to have /** comments
        if any(sig.startswith(k) for k in ("struct ", "enum ", "union ", "typedef ")):
            continue
        body = extract_body(code, m.end() - 1)
        if body is None or len(body) < 15:
            continue

        sig_line = f"\n\nSignature: {sig}" if rng.random() < sig_prob else ""
        prompt = (
            "### User:\n"
            "Write the Linux kernel C function for this specification:\n\n"
            f"{comment}{sig_line}\n\n"
            "### Assistant:\n"
        )
        answer = f"{sig}\n{body}"
        pairs.append((prompt, answer))
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src_dir", default="/tmp/linux-src")
    p.add_argument("--out_dir", default="data_linux_sft")
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--sig_prob", type=float, default=0.25, help="fraction of prompts that include Signature:")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    if not os.path.isdir(args.src_dir):
        fetch_linux(args.src_dir, DEFAULT_SUBDIRS)

    c_files = []
    for dirpath, _, filenames in os.walk(args.src_dir):
        for fn in filenames:
            if fn.endswith(".c"):
                c_files.append(os.path.join(dirpath, fn))
    c_files.sort()
    print(f"scanning {len(c_files):,} .c files in {args.src_dir} ...")

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    rng = random.Random(args.seed)
    raw_pairs = []
    for path in c_files:
        raw_pairs.extend(extract_pairs_from_file(path, rng, args.sig_prob))
    print(f"found {len(raw_pairs):,} raw (kernel-doc -> function) pairs")

    tokenized = []
    previews = []
    for prompt, answer in raw_pairs:
        p_ids = enc.encode_ordinary(prompt)
        a_ids = enc.encode_ordinary(answer) + [eot]
        if len(p_ids) + len(a_ids) <= args.max_tokens and len(a_ids) >= 8:
            tokenized.append((p_ids, a_ids))
            if len(previews) < 5:
                previews.append((prompt, answer))

    random.Random(args.seed).shuffle(tokenized)
    n_val = max(1, int(len(tokenized) * args.val_frac))
    val_data = tokenized[:n_val]
    train_data = tokenized[n_val:]

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(train_data, os.path.join(args.out_dir, "train.pt"))
    torch.save(val_data, os.path.join(args.out_dir, "val.pt"))
    with open(os.path.join(args.out_dir, "preview.txt"), "w", encoding="utf-8") as f:
        for idx, (pr, an) in enumerate(previews, 1):
            f.write(f"=== EXAMPLE {idx} ===\n{pr}{an}\n\n")

    avg_len = sum(len(p) + len(a) for p, a in tokenized) / max(1, len(tokenized))
    print(
        f"kept {len(tokenized):,} pairs (<= {args.max_tokens} tokens, avg {avg_len:.0f} tokens) | "
        f"train={len(train_data):,} | val={len(val_data):,}"
    )
    print(f"saved to {args.out_dir}/ (preview in {args.out_dir}/preview.txt)")


if __name__ == "__main__":
    main()
