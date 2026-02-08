#!/usr/bin/env python
"""Model (.pt) dosyasının içeriğini gösterir."""
import argparse
import sys

sys.path.insert(0, ".")

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="checkpoints/dqn_best.pt")
    args = ap.parse_args()

    state_dict = torch.load(args.model, map_location="cpu")
    print(f"Dosya: {args.model}")
    print(f"Anahtarlar (layer isimleri): {list(state_dict.keys())}\n")

    for name, param in state_dict.items():
        print(f"{name}")
        print(f"  shape: {param.shape}")
        print(f"  dtype: {param.dtype}")
        print(f"  min/max: {param.min().item():.4f} / {param.max().item():.4f}")
        print(f"  ortalama: {param.mean().item():.4f}")
        print(f"  değerler (ilk 5): {param.flatten()[:5].tolist()}")
        print()


if __name__ == "__main__":
    main()
