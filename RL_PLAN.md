# Chrome Dino – Deep RL Planı

## 1. Giriş Parametreleri (State / Input)

Sinir ağına her adımda verilen **state** vektörü — `game/env.py` → `_get_state()`:

| İndis | Parametre      | Açıklama                          | Aralık   | Tip   |
|-------|----------------|-----------------------------------|----------|-------|
| 0     | `dino_y_norm`  | Dinozor dikey konumu (normalize)  | ~[-0.7, 1] | float |
| 1     | `dino_vy_norm` | Dinozor dikey hızı                | [-1, 1]  | float |
| 2     | `obstacle_dist`| En yakın engel mesafesi (norm.)   | [-1, 2]  | float |
| 3     | `speed_norm`   | Oyun hızı (norm.)                 | [0, 1]   | float |

**Boyut:** `(4,)` — 4 elemanlı numpy array, `float32`.

```python
state = env._get_state()  # shape: (4,)
```

---

## 2. Çıkış Parametreleri (Action / Output)

DQN ağı her state için **2 Q-değeri** üretir; en yüksek olan seçilir:

| Değer | Aksiyon  | Açıklama     |
|-------|----------|--------------|
| 0     | `NOOP`   | Hiçbir şey   |
| 1     | `JUMP`   | Zıpla        |

**Çıkış:** `int` ∈ {0, 1} veya argmax over Q-values.

```python
# Ağ çıkışı: Q(s,0) ve Q(s,1)
q_values = model(state)   # shape: (2,)
action = argmax(q_values) # 0 veya 1
```

---

## 3. Reward (Ödül)

| Olay           | Ödül  |
|----------------|-------|
| Hayatta kalmak | +0.1  |
| Çarpışma       | -1.0  |

---

## 4. Mimari Planı

```
┌─────────────────────────────────────────────────────────────┐
│                      DQN MİMARİSİ                            │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│   Input (4)  ──►  Dense(64) ──► ReLU ──►  Dense(64) ──► ReLU  │
│                                                              │
│        ─────────────────────────────────────►  Dense(2)     │
│                                                      │       │
│                                              [Q(0), Q(1)]   │
│                                                      │       │
│                                              argmax → action │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. Dosya Yapısı

```
Chrome_Dino/
├── game/
│   └── env.py              # Mevcut ortam
├── rl/
│   ├── __init__.py
│   ├── model.py            # Q-network
│   └── dqn_agent.py        # DQN ajanı (replay buffer, epsilon-greedy)
├── train_dqn.py            # Eğitim scripti
├── play_trained.py         # Eğitilmiş model ile oynat
├── RL_PLAN.md              # Bu dosya
└── requirements.txt
```

---

## 6. Hyperparametreler

| Parametre        | Değer  | Açıklama                    |
|------------------|--------|-----------------------------|
| `state_dim`      | 4      | State boyutu                |
| `action_dim`     | 2      | Aksiyon sayısı              |
| `hidden_dim`     | 64     | Gizli katman nöron sayısı   |
| `lr`             | 1e-3   | Öğrenme oranı               |
| `gamma`          | 0.99   | Discount factor             |
| `epsilon_start`  | 1.0    | Başlangıç exploration       |
| `epsilon_end`    | 0.01   | Minimum exploration         |
| `epsilon_decay`  | 0.995  | Episod başına decay          |
| `buffer_size`    | 10_000 | Replay buffer kapasitesi    |
| `batch_size`     | 64     | Mini-batch boyutu           |
| `target_update`  | 100    | Target network güncelleme   |

---

## 7. Eğitim Akışı

```
1. env.reset() → state
2. agent.select_action(state)  [epsilon-greedy]
3. env.step(action) → next_state, reward, done, info
4. agent.store(state, action, reward, next_state, done)
5. agent.learn()  [buffer’dan sample, Q-loss, backward]
6. state = next_state
7. done ise → reset, epsilon decay
8. N episode’a kadar tekrarla
```

---

## 8. Bağımlılıklar

```
pygame>=2.5.0
numpy>=1.24.0
torch>=2.0.0
```

---

## 9. Kullanım

```bash
# 1. Bağımlılıkları kur
pip install -r requirements.txt

# 2. Canlı eğitim (pencere açık, izleyebilirsin)
python train_dqn.py --episodes 1000

# 3. Hızlı eğitim (görüntü yok)
python train_dqn.py --episodes 2000 --no-render

# 4. Eğitilmiş AI ile oynat
python play_trained.py --model checkpoints/dqn_best.pt
```

**Cihaz:** CPU/CUDA otomatik seçilir. Küçük ağ için CPU yeterli.

---

## 10. Metrikler

- **Episode reward:** Toplam ödül
- **Episode length:** Adım sayısı
- **Epsilon:** Güncel exploration oranı
- **Loss:** Q-learning loss
- **Best score:** En yüksek skor (info["score"])
