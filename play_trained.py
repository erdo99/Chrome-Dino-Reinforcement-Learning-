#!/usr/bin/env python
"""Eğitilmiş DQN modeli ile oyna."""
import argparse
import sys

sys.path.insert(0, ".")

from game.env import DinoEnv, play_human
from rl.dqn_agent import DQNAgent


def play_ai(env: DinoEnv, agent: DQNAgent, max_steps: int = 0) -> None:
    """AI oynar; max_steps=0 ise sınırsız."""
    state, info = env.reset()
    step = 0
    while True:
        action = agent.select_action(state, training=False)
        state, reward, term, trunc, info = env.step(action)
        step += 1
        if term or trunc:
            print(f"Game Over! Skor: {info['score']}")
            state, info = env.reset()
            step = 0
        if max_steps and step >= max_steps:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="checkpoints/dqn_best.pt", help="Model dosyası")
    ap.add_argument("--human", action="store_true", help="İnsan oynar (model yok)")
    args = ap.parse_args()

    env = DinoEnv(render=True)
    if args.human:
        play_human(env)
    else:
        agent = DQNAgent()
        agent.load(args.model)
        try:
            play_ai(env, agent)
        except KeyboardInterrupt:
            pass
    env.close()


if __name__ == "__main__":
    main()
