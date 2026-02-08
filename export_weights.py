#!/usr/bin/env python
"""PyTorch model ağırlıklarını JSON olarak export et (JS'te kullanım için)."""
import argparse
import json
import sys

sys.path.insert(0, ".")

import torch

from rl.model import DQN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="checkpoints/dqn_best.pt")
    ap.add_argument("--out", type=str, default="dino_web/model_weights.json")
    args = ap.parse_args()

    net = DQN()
    net.load_state_dict(torch.load(args.model, map_location="cpu"))
    net.eval()

    weights = {}
    for name, param in net.state_dict().items():
        weights[name] = param.tolist()

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(weights, f, indent=2)

    print(f"Export edildi: {args.out}")


if __name__ == "__main__":
    main()
