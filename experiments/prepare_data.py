"""Prepare local dataset caches for Split-CIFAR-100 and WikiText-2 (GPT-2 & Qwen2.5).

Downloads open HuggingFace Parquet mirrors and saves fast tensor caches under data/:
  - data/cifar100_tensors.pt  (50k train / 10k test uint8 images)
  - data/wikitext2_gpt2.pt    (WikiText-2 raw tokenized with GPT-2 BPE)
  - data/wikitext2_qwen25.pt  (WikiText-2 raw tokenized with Qwen2.5 BPE)

Usage:
  uv run python experiments/prepare_data.py --all
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoTokenizer


def prepare_cifar100(out_path: Path) -> None:
    if out_path.exists():
        print(f"[skip] {out_path} already exists")
        return

    def _load_split(fname: str):
        p = hf_hub_download("uoft-cs/cifar100", fname, repo_type="dataset")
        tbl = pq.read_table(p)
        imgs_raw = tbl["img"].to_pylist()
        labels = tbl["fine_label"].to_pylist()
        xs = np.empty((len(imgs_raw), 3, 32, 32), dtype=np.uint8)
        for i, item in enumerate(imgs_raw):
            b = item["bytes"] if isinstance(item, dict) else item
            arr = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)
            xs[i] = arr.transpose(2, 0, 1)
        return torch.from_numpy(xs), torch.tensor(labels, dtype=torch.long)

    tr_x, tr_y = _load_split("cifar100/train-00000-of-00001.parquet")
    te_x, te_y = _load_split("cifar100/test-00000-of-00001.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tr_x": tr_x, "tr_y": tr_y, "te_x": te_x, "te_y": te_y}, out_path)
    print(f"[ok] Saved {out_path}: train={tuple(tr_x.shape)}, test={tuple(te_x.shape)}")


def prepare_wikitext2(model_name: str, out_path: Path) -> None:
    if out_path.exists():
        print(f"[skip] {out_path} already exists")
        return
    tok = AutoTokenizer.from_pretrained(model_name)
    out = {}
    for split, fname in [
        ("train", "wikitext-2-raw-v1/train-00000-of-00001.parquet"),
        ("validation", "wikitext-2-raw-v1/validation-00000-of-00001.parquet"),
        ("test", "wikitext-2-raw-v1/test-00000-of-00001.parquet"),
    ]:
        p = hf_hub_download("Salesforce/wikitext", fname, repo_type="dataset")
        tbl = pq.read_table(p)
        text = "\n\n".join(t for t in tbl["text"].to_pylist() if t)
        ids = tok.encode(text)
        out[split] = torch.tensor(ids, dtype=torch.long)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_path)
    print(f"[ok] Saved {out_path} ({model_name}): " + ", ".join(f"{k}={v.numel()}" for k, v in out.items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--cifar100", action="store_true")
    parser.add_argument("--wt2-gpt2", action="store_true")
    parser.add_argument("--wt2-qwen25", action="store_true")
    args = parser.parse_args()

    if not (args.all or args.cifar100 or args.wt2_gpt2 or args.wt2_qwen25):
        args.all = True

    if args.all or args.cifar100:
        prepare_cifar100(Path("data/cifar100_tensors.pt"))
    if args.all or args.wt2_gpt2:
        prepare_wikitext2("gpt2", Path("data/wikitext2_gpt2.pt"))
    if args.all or args.wt2_qwen25:
        prepare_wikitext2("Qwen/Qwen2.5-1.5B", Path("data/wikitext2_qwen25.pt"))


if __name__ == "__main__":
    main()
