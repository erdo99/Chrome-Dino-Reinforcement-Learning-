#!/usr/bin/env python
"""Chrome Dino oyununu çalıştır (insan oynar). SPACE = zıpla."""

import sys

# Proje kökü path'e eklensin
sys.path.insert(0, ".")

from game.env import DinoEnv, play_human


def main():
    env = DinoEnv(render=True)
    try:
        play_human(env)
    finally:
        env.close()


if __name__ == "__main__":
    main()
