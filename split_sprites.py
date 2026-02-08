"""
Sprite sheet'i tek tek görsellere böler.

Kullanım:
  # Tüm sprites → assets/sprites/ (sprite_000.png, sprite_001.png, ...)
  python split_sprites.py sprite_sheet.png --out assets/sprites

  # Tekil asset'ler (oyunda kullanılır)
  python split_sprites.py --copy-dino dino.png
  python split_sprites.py --copy-cactus-small kucuk.png
  python split_sprites.py --copy-cactus-large buyuk.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pygame


def rgba_to_binary(rgba: np.ndarray, bg_threshold: int = 30) -> np.ndarray:
    """Siyaha yakın = arka plan (0), diğerleri = sprite (1)."""
    if rgba.ndim == 3:
        gray = np.mean(rgba[:, :, :3], axis=2)
    else:
        gray = rgba
    return (gray > bg_threshold).astype(np.uint8)


def label_components(bin_arr: np.ndarray) -> tuple[np.ndarray, int]:
    """4-bağlı connected components. (label_map, num_labels)."""
    h, w = bin_arr.shape
    label = np.zeros_like(bin_arr, dtype=np.int32)
    next_id = 1
    for i in range(h):
        for j in range(w):
            if not bin_arr[i, j] or label[i, j]:
                continue
            stack = [(i, j)]
            label[i, j] = next_id
            while stack:
                r, c = stack.pop()
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and bin_arr[nr, nc] and not label[nr, nc]:
                        label[nr, nc] = next_id
                        stack.append((nr, nc))
            next_id += 1
    return label, next_id - 1


def bounding_boxes(label: np.ndarray, n: int) -> list[tuple[int, int, int, int]]:
    """Her label için (y_min, x_min, y_max, x_max)."""
    boxes = [(label.shape[0], label.shape[1], 0, 0) for _ in range(n + 1)]
    for i in range(label.shape[0]):
        for j in range(label.shape[1]):
            k = label[i, j]
            if k == 0:
                continue
            y0, x0, y1, x1 = boxes[k]
            boxes[k] = (min(y0, i), min(x0, j), max(y1, i + 1), max(x1, j + 1))
    out = []
    for k in range(1, n + 1):
        y0, x0, y1, x1 = boxes[k]
        if y1 > y0 and x1 > x0:
            out.append((y0, x0, y1, x1))
    return out


def extract_sprites(
    sheet_path: str,
    out_dir: str,
    min_w: int = 5,
    min_h: int = 5,
    bg_threshold: int = 30,
) -> list[str]:
    """Sprite sheet'i yükle, parçalara böl, out_dir'e kaydet. Kaydedilen dosya yollarını döner."""
    _ensure_pygame_display()
    img = pygame.image.load(sheet_path).convert_alpha()
    w, h = img.get_size()
    buf = pygame.image.tostring(img, "RGBA", False)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))

    bin_arr = rgba_to_binary(arr, bg_threshold)
    label, n = label_components(bin_arr)
    boxes = bounding_boxes(label, n)

    # (y,x) ile sırala: üstten alta, soldan sağa
    boxes.sort(key=lambda b: (b[0], b[1]))

    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for idx, (y0, x0, y1, x1) in enumerate(boxes):
        bw, bh = x1 - x0, y1 - y0
        if bw < min_w or bh < min_h:
            continue
        rect = pygame.Rect(x0, y0, bw, bh)
        surf = pygame.Surface((bw, bh), pygame.SRCALPHA)
        surf.blit(img, (0, 0), rect)
        name = f"sprite_{idx:03d}.png"
        path = os.path.join(out_dir, name)
        pygame.image.save(surf, path)
        saved.append(path)
    return saved


def _ensure_pygame_display() -> None:
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)


def copy_asset(src: str, dst: str, size: tuple[int, int] | None) -> None:
    """PNG yükle, gerekirse ölçekle, kaydet."""
    _ensure_pygame_display()
    img = pygame.image.load(src).convert_alpha()
    if size:
        img = pygame.transform.scale(img, size)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    pygame.image.save(img, dst)
    print("Kaydedildi:", dst)


def copy_dino(src: str, dst: str = "assets/dino.png", size: tuple[int, int] = (44, 47)) -> None:
    """Tek dino PNG'ini assets/dino.png yapar."""
    copy_asset(src, dst, size)


def copy_cactus(src: str, dst: str = "assets/cactus.png", size: tuple[int, int] = (34, 50)) -> None:
    """Tek kaktüs PNG'ini assets/cactus.png yapar (geri uyumluluk)."""
    copy_asset(src, dst, size)


def copy_cactus_small(src: str, dst: str = "assets/cactus_small.png", size: tuple[int, int] = (17, 35)) -> None:
    """Küçük kaktüs PNG'ini assets/cactus_small.png yapar."""
    copy_asset(src, dst, size)


def copy_cactus_large(src: str, dst: str = "assets/cactus_large.png", size: tuple[int, int] = (25, 50)) -> None:
    """Büyük kaktüs PNG'ini assets/cactus_large.png yapar."""
    copy_asset(src, dst, size)


def main():
    ap = argparse.ArgumentParser(description="Sprite sheet böl veya tek dino kopyala.")
    ap.add_argument("sheet", nargs="?", help="Sprite sheet PNG yolu")
    ap.add_argument("--out", "-o", default="assets/sprites", help="Çıktı klasörü")
    ap.add_argument("--min-w", type=int, default=5)
    ap.add_argument("--min-h", type=int, default=5)
    ap.add_argument("--bg", type=int, default=30, help="Arka plan eşiği (0–255)")
    ap.add_argument("--copy-dino", metavar="PNG", help="Bu dosyayı assets/dino.png yap")
    ap.add_argument("--copy-cactus", metavar="PNG", help="Bu dosyayı assets/cactus.png yap (geri uyumluluk)")
    ap.add_argument("--copy-cactus-small", metavar="PNG", help="Küçük kaktüs → assets/cactus_small.png")
    ap.add_argument("--copy-cactus-large", metavar="PNG", help="Büyük kaktüs → assets/cactus_large.png")
    args = ap.parse_args()

    def do_copy(attr: str, fn) -> bool:
        path = getattr(args, attr, None)
        if not path:
            return False
        if not os.path.isfile(path):
            print("Dosya bulunamadı:", path)
            sys.exit(1)
        fn(path)
        return True

    if do_copy("copy_dino", copy_dino):
        return
    if do_copy("copy_cactus", copy_cactus):
        return
    if do_copy("copy_cactus_small", copy_cactus_small):
        return
    if do_copy("copy_cactus_large", copy_cactus_large):
        return

    if not args.sheet:
        ap.error("sprite sheet yolu gerekli (veya --copy-dino / --copy-cactus-small / --copy-cactus-large)")
    if not os.path.isfile(args.sheet):
        print("Dosya bulunamadı:", args.sheet)
        sys.exit(1)

    out_dir = os.path.normpath(args.out)
    paths = extract_sprites(
        args.sheet,
        out_dir,
        min_w=args.min_w,
        min_h=args.min_h,
        bg_threshold=args.bg,
    )
    print(f"{len(paths)} sprite kaydedildi: {out_dir}")
    for p in paths:
        print("  ", p)


if __name__ == "__main__":
    main()
