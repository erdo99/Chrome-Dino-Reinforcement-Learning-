"""Ortamı headless test et (penceresiz)."""
import sys
sys.path.insert(0, ".")

from game.env import DinoEnv, ACTION_JUMP, ACTION_NOOP

def main():
    env = DinoEnv(render=False)
    state, info = env.reset(seed=42)
    total_reward = 0.0
    for step in range(200):
        # Basit kural: engel yakınsa zıpla
        action = ACTION_JUMP if state[2] < 0.25 and state[1] >= 0 else ACTION_NOOP
        state, reward, term, trunc, info = env.step(action)
        total_reward += reward
        if term or trunc:
            print(f"Episode ended: score={info['score']}, total_reward={total_reward:.1f}")
            state, info = env.reset(seed=42)
            total_reward = 0.0
    env.close()
    print("Headless test OK.")

if __name__ == "__main__":
    main()
