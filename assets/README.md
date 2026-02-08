# Assets

Place **PNG** files in this folder:

| File | Description | Recommended size |
|------|-------------|------------------|
| `dino.png` | Dinosaur sprite | ~44×47 px |
| `cactus_small.png` | Small cactus | ~17×35 px |
| `cactus_large.png` | Large cactus | ~25×50 px (Chromium compatible) |

The game randomly spawns **small** or **large** cacti. If neither exists, it uses `cactus.png` for both types (scaled) if present. If none exist, simple rectangles are drawn.

---

## Splitting a sprite sheet

If **all sprites** (dino, cacti, etc.) are in a single sheet:

```bash
python split_sprites.py "sprite_sheet.png" --out assets/sprites
```

Output: `assets/sprites/sprite_000.png`, `sprite_001.png` ...

For **individual images**:

```bash
python split_sprites.py --copy-dino "dino.png"
python split_sprites.py --copy-cactus-small "small_cactus.png"
python split_sprites.py --copy-cactus-large "large_cactus.png"
```

You can use these commands with the corresponding `sprite_00X.png` file after splitting small/large cactus from a sprite sheet.
