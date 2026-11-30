#!/usr/bin/env python3
"""Downloads TinyLlama checkpoints (15M / 42M / 110M) and SentencePiece tokenizer for llmserve."""

import argparse
import os
import urllib.request

URLS = {
    "tokenizer": (
        "tokenizer.bin",
        "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin",
    ),
    "15m": (
        "stories15M.bin",
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
    ),
    "42m": (
        "stories42M.bin",
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin",
    ),
    "110m": (
        "stories110M.bin",
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin",
    ),
}


def download(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"[skip] {dest} ({os.path.getsize(dest) / 1048576:.1f} MB)")
        return
    print(f"[download] {url} -> {dest}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    print(f"[done] {dest} ({os.path.getsize(dest) / 1048576:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["15m", "42m", "110m"], default="42m")
    parser.add_argument("--out-dir", default="models")
    args = parser.parse_args()

    tok_name, tok_url = URLS["tokenizer"]
    download(tok_url, os.path.join(args.out_dir, tok_name))

    mdl_name, mdl_url = URLS[args.size]
    download(mdl_url, os.path.join(args.out_dir, mdl_name))


if __name__ == "__main__":
    main()
