# Chrome Dino – DQN ile Otomatik Oynama

Chrome’un offline dino oyununu **Deep Q-Network (DQN)** ile oynayan bir Reinforcement Learning projesi. Pygame ortamında eğitilen model, gerçek Chromium oyununda da çalışacak şekilde JavaScript’e taşınmıştır.

![Chrome Dino](assets/dino.png)

---

## Ne Yaptık?

1. **Pygame ortamı** – Chrome Dino benzeri kaktüs atlama oyunu (gym-like API)
2. **DQN eğitimi** – Epsilon-greedy, replay buffer, target network ile öğrenen ajan
3. **Model export** – PyTorch ağırlıklarını JSON’a çevirip tarayıcıda kullanma
4. **Chromium entegrasyonu** – [wayou/t-rex-runner](https://github.com/wayou/t-rex-runner) klonuna AI bağlama; Space ile başlat, model otomatik oynar

---

## Model Mimarisi

| Katman      | Girdi → Çıktı      |
|-------------|--------------------|
| Giriş       | 4 → 64 (ReLU)      |
| Gizli       | 64 → 64 (ReLU)     |
| Çıkış       | 64 → 2 (Q-değerleri) |

**State (4 boyut):**
- `dino_y_norm` – Dino dikey konumu
- `dino_vy_norm` – Dino dikey hızı
- `obstacle_dist` – En yakın engel mesafesi (normalize)
- `speed_norm` – Oyun hızı

**Actions (2):**
- `0` = NOOP (hiçbir şey)
- `1` = JUMP (zıpla)

**Reward:**
- Her adım: +0.1
- Çarpışma: -1.0

Model, engel yaklaştığında zıplama kararı vererek skor almayı öğrenir. Eğitimde sadece kaktüsler var; Chromium’daki pterodaktillere (uçan dinozor) göre henüz eğitilmedi (ileride eklenebilir).

---

## Proje Yapısı

```
Chrome_Dino/
├── game/
│   └── env.py           # Pygame ortamı (state, step, reset)
├── rl/
│   ├── model.py         # DQN ağı (4→64→64→2)
│   └── dqn_agent.py     # Replay buffer, epsilon-greedy, öğrenme
├── train_dqn.py         # Eğitim scripti
├── play_trained.py      # Pygame'de eğitilmiş model ile oyna
├── export_weights.py    # .pt → model_weights.json (web için)
├── checkpoints/         # Eğitilmiş modeller (dqn_best.pt dahil, dqn_ep*.pt eğitimde oluşur)
├── dino_web/            # Basit canvas oyunu + AI (test)
├── chrome_dino_clone/   # Chromium oyun klonu + DQN entegrasyonu
│   ├── index.html, index.js, index.css
│   ├── ai.js            # DQN forward pass, state mapping
│   └── model_weights.json
└── RL_PLAN.md           # Detaylı mimari ve plan
```

---

## Kurulum

```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1
# Linux/Mac: source venv/bin/activate

pip install -r requirements.txt
```

---

## Kullanım

### 1. İnsan ile oyna (Pygame)
```bash
python run_game.py
```
SPACE = zıpla

### 2. Kendi modelini eğit
```bash
python train_dqn.py --episodes 2000
```

| Parametre      | Varsayılan | Açıklama                    |
|----------------|------------|-----------------------------|
| `--episodes`   | 1000       | Eğitim episode sayısı       |
| `--render`     | True       | Oyunu canlı göster          |
| `--no-render`  | -          | Headless (daha hızlı) eğitim|
| `--save-dir`   | checkpoints| Model kayıt klasörü         |
| `--save-every` | 100        | Her N episode'da kaydet     |

**Örnek – hızlı eğitim:**
```bash
python train_dqn.py --no-render --episodes 2000 --save-every 200
```

En iyi skor `checkpoints/dqn_best.pt` dosyasına yazılır. Bunu web için export edebilirsin:
```bash
python export_weights.py --model checkpoints/dqn_best.pt --out chrome_dino_clone/model_weights.json
```

### 3. Eğitilmiş model ile oyna (Pygame)
```bash
python play_trained.py --model checkpoints/dqn_best.pt
```

### 4. Eğitilen modeli web için export et
```bash
python export_weights.py --model checkpoints/dqn_best.pt --out chrome_dino_clone/model_weights.json
```

### 5. Chromium oyununda AI test et
```bash
cd chrome_dino_clone
python -m http.server 8080
```
Tarayıcıda `http://localhost:8080` → Space ile başlat → AI otomatik oynar.  
**A** tuşu: AI / Manuel geçiş.

---

## Teknolojiler

- **Python**: Pygame, PyTorch, NumPy
- **JavaScript**: Vanilla JS, Canvas
- **RL**: DQN (Deep Q-Network), replay buffer, target network, epsilon-greedy

---

## Lisans ve Kaynak

- Bu proje **MIT** lisansı altındadır.
- `chrome_dino_clone/` içindeki oyun [wayou/t-rex-runner](https://github.com/wayou/t-rex-runner) tabanlıdır (Chromium kaynaklı, BSD-3-Clause). Orijinal LICENSE dosyası korunmuştur.

---

## İleride Yapılabilecekler

- [ ] Pterodaktil (uçan dinozor) ekleyip duck aksiyonu ile eğitim
- [ ] State’e engel tipi ve yükseklik parametreleri ekleme
- [ ] PPO / A3C gibi farklı algoritmalar deneme
