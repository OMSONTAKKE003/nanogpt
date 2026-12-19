"""Download tiny_shakespeare and build a character-level dataset in data/."""
import os
import pickle
import urllib.request

import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "input.txt")
    if not os.path.exists(path):
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, path)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    print(f"dataset length: {len(text):,} chars")

    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    print(f"vocab size: {len(chars)}")

    n = int(0.9 * len(text))
    train_ids = np.array([stoi[c] for c in text[:n]], dtype=np.uint16)
    val_ids = np.array([stoi[c] for c in text[n:]], dtype=np.uint16)
    train_ids.tofile(os.path.join(DATA_DIR, "train.bin"))
    val_ids.tofile(os.path.join(DATA_DIR, "val.bin"))
    with open(os.path.join(DATA_DIR, "meta.pkl"), "wb") as f:
        pickle.dump({"vocab_size": len(chars), "stoi": stoi, "itos": itos}, f)
    print(f"train: {len(train_ids):,} tokens | val: {len(val_ids):,} tokens")


if __name__ == "__main__":
    main()
