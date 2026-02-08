# Asset'ler

Bu klasöre **PNG** dosyalarını koy:

| Dosya | Açıklama | Önerilen boyut |
|-------|----------|----------------|
| `dino.png` | Dinozor sprite’ı | ~44×47 px |
| `cactus_small.png` | Küçük kaktüs | ~17×35 px |
| `cactus_large.png` | Büyük kaktüs | ~25×50 px (Chromium uyumlu) |

Oyun rastgele **küçük** veya **büyük** kaktüs spawn eder. İkisi de yoksa `cactus.png` varsa onu her iki tür için kullanır (ölçeklenir). Hiçbiri yoksa basit dikdörtgen çizilir.

---

## Sprite sheet'i parçalara ayırma

**Tüm sprites** (dino, kaktüsler, vs.) tek bir sheet’teyse:

```bash
python split_sprites.py "sprite_sheet.png" --out assets/sprites
```

Çıktı: `assets/sprites/sprite_000.png`, `sprite_001.png` ...

**Tekil görseller** için:

```bash
python split_sprites.py --copy-dino "dino.png"
python split_sprites.py --copy-cactus-small "kucuk_kaktus.png"
python split_sprites.py --copy-cactus-large "buyuk_kaktus.png"
```

Küçük/büyük kaktüsü sprite sheet’ten böldükten sonra ilgili `sprite_00X.png` dosyasıyla bu komutları kullanabilirsin.
