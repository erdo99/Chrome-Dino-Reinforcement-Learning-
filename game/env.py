"""
Chrome Dino - Reinforcement Learning için Pygame ortamı.

Gym-like API:
  - reset() -> state, info
  - step(action) -> state, reward, terminated, truncated, info
  - Actions: 0 = hiçbir şey, 1 = zıpla
"""

import os
import pygame
import numpy as np
from typing import Any

# Sabitler (Chromium offline.js ile uyumlu: https://source.chromium.org)
SCREEN_W = 800
SCREEN_H = 400
GROUND_Y = 340
FPS = 60
DINO_W, DINO_H = 44, 47
CACTUS_SMALL_W, CACTUS_SMALL_H = 17, 35
CACTUS_LARGE_W, CACTUS_LARGE_H = 25, 50  # Chromium: 25x50

# Asset yolları (proje kökü/assets)
_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")

# Aksiyonlar
ACTION_NOOP = 0
ACTION_JUMP = 1
N_ACTIONS = 2


class DinoEnv:
    """Chrome Dino benzeri oyun - RL için uyarlanmış ortam."""

    def __init__(self, render: bool = True, speed: float = 6.0):
        self.render_mode = render
        self.base_speed = speed
        self.screen = None
        self.clock = None

        # Chromium offline.js config: SPEED=6, ACCELERATION=0.001, MAX_SPEED=13
        # GRAVITY=0.6, INITIAL_JUMP_VELOCITY=12 (bizde -12 = yukarı)
        self.dino_x = 80
        self.dino_y = GROUND_Y
        self.dino_vy = 0
        self.gravity = 0.6
        self.jump_strength = -12
        self.is_jumping = False
        self.game_speed = speed
        self.acceleration = 0.001
        self.max_speed = 13.0
        self.distance_ran = 0.0

        # Engeller: liste [(x, type, w, h), ...] type: 0=small, 1=large
        self.obstacles: list[tuple[float, int, int, int]] = []
        self.frame_count = 0

        # Asset'ler (dino, cactus_small, cactus_large) – yoksa basit çizim
        self._dino_img = None
        self._cactus_small_img = None
        self._cactus_large_img = None
        # Maske tabanlı çarpışma (sprite şekline uygun, saydam pikseller sayılmaz)
        self._dino_mask = None
        self._cactus_small_mask = None
        self._cactus_large_mask = None

    def _make_mask(self, surf: pygame.Surface) -> pygame.mask.Mask:
        """Yüzeyden maske oluştur; alfa > 127 olan pikseller katı sayılır."""
        return pygame.mask.from_surface(surf, threshold=127)

    def _load_assets(self) -> None:
        """assets/dino.png, cactus_small.png, cactus_large.png yükle. Yoksa basit çizim."""
        base = _ASSETS_DIR
        try:
            p = os.path.join(base, "dino.png")
            if os.path.isfile(p):
                img = pygame.image.load(p).convert_alpha()
                self._dino_img = pygame.transform.scale(img, (DINO_W, DINO_H))
                self._dino_mask = self._make_mask(self._dino_img)
            else:
                print("assets/dino.png bulunamadı – basit çizim kullanılıyor.")
        except Exception as e:
            print("dino.png yüklenemedi:", e)
        def load_cactus(fname: str, w: int, h: int):
            p = os.path.join(base, fname)
            if os.path.isfile(p):
                img = pygame.image.load(p).convert_alpha()
                return pygame.transform.scale(img, (w, h))
            return None

        for name, attr_img, attr_mask, w, h in [
            ("cactus_small.png", "_cactus_small_img", "_cactus_small_mask", CACTUS_SMALL_W, CACTUS_SMALL_H),
            ("cactus_large.png", "_cactus_large_img", "_cactus_large_mask", CACTUS_LARGE_W, CACTUS_LARGE_H),
        ]:
            try:
                img = load_cactus(name, w, h)
                if img is None and os.path.isfile(os.path.join(base, "cactus.png")):
                    img = load_cactus("cactus.png", w, h)
                if img is not None:
                    setattr(self, attr_img, img)
                    setattr(self, attr_mask, self._make_mask(img))
                else:
                    print(f"assets/{name} (ve cactus.png) bulunamadı – basit çizim.")
            except Exception as e:
                print(f"{name} yüklenemedi:", e)

    def _get_state(self) -> np.ndarray:
        """RL için state vektörü. En yakın engel baz alınır."""
        dist = 2.0
        for ox, _, ow, _ in self.obstacles:
            if ox + ow > 0:
                dist = min(dist, (ox - self.dino_x) / SCREEN_W)
        return np.array([
            (self.dino_y - 200) / 200,
            np.clip(self.dino_vy / 20, -1, 1),
            np.clip(dist, -1, 2),
            np.clip(self.game_speed / 20, 0, 1),
        ], dtype=np.float32)

    def _spawn_obstacle_group(self) -> None:
        """Chromium tarzı: 1–3 kaktüs (aynı tür veya karışık), GAP_COEFFICIENT ≈ 0.6."""
        n = int(np.random.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))
        t = int(np.random.choice([0, 1]))
        min_gap = int(120 * 0.6 + (CACTUS_SMALL_W if t == 0 else CACTUS_LARGE_W) * self.game_speed)
        min_gap = max(60, min(min_gap, 180))
        start_x = SCREEN_W + np.random.randint(min_gap, int(min_gap * 1.5))
        for _ in range(n):
            w = CACTUS_SMALL_W if t == 0 else CACTUS_LARGE_W
            h = CACTUS_SMALL_H if t == 0 else CACTUS_LARGE_H
            self.obstacles.append((float(start_x), t, w, h))
            start_x += w + np.random.randint(8, 20)
            if n > 1 and np.random.random() < 0.3:
                t = 1 - t

    def _collision_one(self, ox: float, otype: int, ow: int, oh: int) -> bool:
        oy = GROUND_Y - oh + 10
        dino_topy = self.dino_y - DINO_H
        cactus_mask = self._cactus_small_mask if otype == 0 else self._cactus_large_mask
        if self._dino_mask is not None and cactus_mask is not None:
            offset = (int(ox - self.dino_x), int(oy - dino_topy))
            return self._dino_mask.overlap(cactus_mask, offset) is not None
        dx, dy = self.dino_x + 4, dino_topy
        dw, dh = DINO_W - 8, DINO_H - 3
        if dx + dw < ox or ox + ow < dx:
            return False
        if dy + dh < oy or oy + oh < dy:
            return False
        return True

    def _collision(self) -> bool:
        return any(self._collision_one(ox, t, w, h) for ox, t, w, h in self.obstacles)

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            np.random.seed(seed)
        self.dino_y = GROUND_Y
        self.dino_vy = 0
        self.is_jumping = False
        self.game_speed = self.base_speed
        self.obstacles = []
        self.distance_ran = 0.0
        self.frame_count = 0
        self.game_speed = self.base_speed
        self._spawn_obstacle_group()
        if self.render_mode and self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
            pygame.display.set_caption("Chrome Dino - RL")
            self.clock = pygame.time.Clock()
            self._load_assets()
        return self._get_state(), {"score": 0}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.frame_count += 1
        reward = 0.1

        if action == ACTION_JUMP and not self.is_jumping:
            self.dino_vy = self.jump_strength
            self.is_jumping = True

        self.dino_vy += self.gravity
        self.dino_y += self.dino_vy
        if self.dino_y >= GROUND_Y:
            self.dino_y = GROUND_Y
            self.dino_vy = 0
            self.is_jumping = False

        self.distance_ran += self.game_speed
        if self.game_speed < self.max_speed:
            self.game_speed = min(self.game_speed + self.acceleration, self.max_speed)

        for i in range(len(self.obstacles) - 1, -1, -1):
            ox, t, w, h = self.obstacles[i]
            self.obstacles[i] = (ox - self.game_speed, t, w, h)
            if self.obstacles[i][0] + w < 0:
                self.obstacles.pop(i)
        if not self.obstacles:
            self._spawn_obstacle_group()

        terminated = self._collision()
        if terminated:
            reward = -1.0

        truncated = False
        info = {"score": int(self.distance_ran), "speed": self.game_speed}

        if self.render_mode and self.screen is not None:
            self._render()

        return self._get_state(), reward, terminated, truncated, info

    def _render(self) -> None:
        pygame.event.pump()
        self.screen.fill((250, 250, 250))
        pygame.draw.line(
            self.screen, (100, 100, 100),
            (0, GROUND_Y + 5), (SCREEN_W, GROUND_Y + 5), 3
        )
        if self._dino_img is not None:
            self.screen.blit(self._dino_img, (self.dino_x, self.dino_y - DINO_H))
        else:
            pygame.draw.rect(self.screen, (80, 80, 80), (self.dino_x, self.dino_y - 50, 40, 50))
        for ox, t, w, h in self.obstacles:
            oy = GROUND_Y - h + 10
            img = self._cactus_small_img if t == 0 else self._cactus_large_img
            if img is not None:
                self.screen.blit(img, (ox, oy))
            else:
                pygame.draw.rect(self.screen, (60, 120, 60), (ox, oy, w, h))
        font = pygame.font.Font(None, 36)
        txt = font.render(f"Score: {int(self.distance_ran)}  Speed: {self.game_speed:.2f}", True, (0, 0, 0))
        self.screen.blit(txt, (20, 20))
        pygame.display.flip()
        if self.clock:
            self.clock.tick(FPS)

    def close(self) -> None:
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None


def play_human(env: DinoEnv) -> None:
    """İnsan oynar: SPACE = zıpla. Game Over'da SPACE ile yeniden başlat."""
    state, info = env.reset()
    running = True
    while running:
        action = ACTION_NOOP
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
                break
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                action = ACTION_JUMP
        if not running:
            break
        state, reward, term, trunc, info = env.step(action)
        if term or trunc:
            if not _show_game_over_and_wait(env, info["score"]):
                break
            state, info = env.reset()
    env.close()


def _show_game_over_and_wait(env: DinoEnv, score: int) -> bool:
    """Game Over mesajı göster, SPACE/ENTER gelene kadar bekle. QUIT ise False döner."""
    if env.screen is None:
        return False
    font = pygame.font.Font(None, 48)
    line1 = font.render("Game Over!", True, (0, 0, 0))
    line2 = font.render(f"Score: {score}", True, (0, 0, 0))
    line3 = font.render("SPACE veya ENTER ile yeniden başla", True, (80, 80, 80))
    r1 = line1.get_rect(center=(SCREEN_W // 2, SCREEN_H // 2 - 30))
    r2 = line2.get_rect(center=(SCREEN_W // 2, SCREEN_H // 2))
    r3 = line3.get_rect(center=(SCREEN_W // 2, SCREEN_H // 2 + 35))
    env.screen.blit(line1, r1)
    env.screen.blit(line2, r2)
    env.screen.blit(line3, r3)
    pygame.display.flip()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return False
            if e.type == pygame.KEYDOWN and e.key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
                return True
        if env.clock:
            env.clock.tick(FPS)


if __name__ == "__main__":
    e = DinoEnv(render=True)
    play_human(e)
