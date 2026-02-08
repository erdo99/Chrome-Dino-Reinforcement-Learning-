# Chrome Dino – Deep RL Plan

## 1. Input Parameters (State / Input)

The **state** vector passed to the neural network at each step — `game/env.py` → `_get_state()`:

| Index | Parameter      | Description                          | Range    | Type  |
|-------|----------------|--------------------------------------|----------|-------|
| 0     | `dino_y_norm`  | Dinosaur vertical position (normalized) | ~[-0.7, 1] | float |
| 1     | `dino_vy_norm` | Dinosaur vertical velocity           | [-1, 1]  | float |
| 2     | `obstacle_dist`| Distance to nearest obstacle (normalized) | [-1, 2] | float |
| 3     | `speed_norm`   | Game speed (normalized)              | [0, 1]   | float |

**Shape:** `(4,)` — 4-element numpy array, `float32`.

```python
state = env._get_state()  # shape: (4,)
```

---

## 2. Output Parameters (Action / Output)

The DQN network outputs **2 Q-values** per state; the highest is selected:

| Value | Action  | Description  |
|-------|---------|--------------|
| 0     | `NOOP`  | Do nothing   |
| 1     | `JUMP`  | Jump         |

**Output:** `int` ∈ {0, 1} or argmax over Q-values.

```python
# Network output: Q(s,0) and Q(s,1)
q_values = model(state)   # shape: (2,)
action = argmax(q_values) # 0 or 1
```

---

## 3. Reward

| Event          | Reward |
|----------------|--------|
| Surviving      | +0.1   |
| Collision      | -1.0   |

---

## 4. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      DQN ARCHITECTURE                        │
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

## 5. File Structure

```
Chrome_Dino/
├── game/
│   └── env.py              # Environment
├── rl/
│   ├── __init__.py
│   ├── model.py            # Q-network
│   └── dqn_agent.py        # DQN agent (replay buffer, epsilon-greedy)
├── train_dqn.py            # Training script
├── play_trained.py         # Play with trained model
├── RL_PLAN.md              # This file
└── requirements.txt
```

---

## 6. Hyperparameters

| Parameter       | Value   | Description                 |
|-----------------|---------|-----------------------------|
| `state_dim`     | 4       | State size                  |
| `action_dim`    | 2       | Number of actions           |
| `hidden_dim`    | 64      | Hidden layer neuron count   |
| `lr`            | 1e-3    | Learning rate               |
| `gamma`         | 0.99    | Discount factor             |
| `epsilon_start` | 1.0     | Initial exploration         |
| `epsilon_end`   | 0.01    | Minimum exploration         |
| `epsilon_decay` | 0.995   | Decay per episode           |
| `buffer_size`   | 10_000  | Replay buffer capacity      |
| `batch_size`    | 64      | Mini-batch size             |
| `target_update` | 100     | Target network update freq  |

---

## 7. Training Flow

```
1. env.reset() → state
2. agent.select_action(state)  [epsilon-greedy]
3. env.step(action) → next_state, reward, done, info
4. agent.store(state, action, reward, next_state, done)
5. agent.learn()  [sample from buffer, Q-loss, backward]
6. state = next_state
7. if done → reset, epsilon decay
8. Repeat for N episodes
```

---

## 8. Dependencies

```
pygame>=2.5.0
numpy>=1.24.0
torch>=2.0.0
```

---

## 9. Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train with live view (window visible)
python train_dqn.py --episodes 1000

# 3. Fast training (no rendering)
python train_dqn.py --episodes 2000 --no-render

# 4. Play with trained AI
python play_trained.py --model checkpoints/dqn_best.pt
```

**Device:** CPU/CUDA is selected automatically. CPU is sufficient for this small network.

---

## 10. Metrics

- **Episode reward:** Total reward
- **Episode length:** Step count
- **Epsilon:** Current exploration rate
- **Loss:** Q-learning loss
- **Best score:** Highest score (info["score"])
