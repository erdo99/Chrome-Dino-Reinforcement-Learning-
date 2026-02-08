#!/usr/bin/env python
"""DQN ile Chrome Dino eğitimi. Canlı izlemek için: python train_dqn.py"""
import argparse
import os
import sys

sys.path.insert(0, ".")

import torch

from game.env import DinoEnv, ACTION_JUMP, ACTION_NOOP
from rl.dqn_agent import DQNAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000, help="Episode sayısı")
    ap.add_argument("--render", action="store_true", default=True, help="Oyunu canlı göster (varsayılan: True)")
    ap.add_argument("--no-render", action="store_true", help="Headless (hızlı) eğitim")
    ap.add_argument("--device", type=str, default=None, help="cuda veya cpu (boş = otomatik)")
    ap.add_argument("--save-dir", type=str, default="checkpoints", help="Model kayıt klasörü")
    ap.add_argument("--save-every", type=int, default=100, help="Her N episode'da kaydet")
    args = ap.parse_args()

    render = args.render and not args.no_render
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")
    print(f"Canlı görüntü: {'Evet' if render else 'Hayır (headless)'}")

    env = DinoEnv(render=render)
    agent = DQNAgent(device=device)

    os.makedirs(args.save_dir, exist_ok=True)
    best_score = 0

    for episode in range(1, args.episodes + 1):
        state, info = env.reset()
        total_reward = 0.0
        steps = 0

        while True:
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store(state, action, reward, next_state, done)
            loss = agent.learn()

            total_reward += reward
            steps += 1
            state = next_state

            if done:
                break

        agent.decay_epsilon()
        score = info.get("score", 0)

        if score > best_score:
            best_score = score
            agent.save(os.path.join(args.save_dir, "dqn_best.pt"))

        if episode % args.save_every == 0:
            agent.save(os.path.join(args.save_dir, f"dqn_ep{episode}.pt"))

        if episode % 10 == 0 or episode == 1:
            print(f"Ep {episode:4d} | Skor: {score:4d} | Adım: {steps:4d} | "
                  f"Ödül: {total_reward:6.1f} | ε: {agent.epsilon:.3f}")

    env.close()
    print(f"\nEğitim bitti. En iyi skor: {best_score}")
    print(f"Model: {args.save_dir}/dqn_best.pt")


if __name__ == "__main__":
    main()
