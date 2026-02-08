# Chrome Dino – Reinforcement Learning with DQN

Play Chrome's offline dino game using **Deep Q-Network (DQN)** – a Reinforcement Learning project. The model is trained in a Pygame environment and exported to JavaScript to run in the real Chromium game.

![Chrome Dino](assets/dino.png)

---

## What's Included

1. **Pygame environment** – Chrome Dino-style cactus-jumping game (gym-like API)
2. **DQN training** – Agent with epsilon-greedy exploration, replay buffer, and target network
3. **Model export** – Convert PyTorch weights to JSON for use in the browser
4. **Chromium integration** – Connect the AI to [wayou/t-rex-runner](https://github.com/wayou/t-rex-runner) clone; press Space to start, the model plays automatically

---

## Model Architecture

| Layer    | Input → Output   |
|----------|------------------|
| Input    | 4 → 64 (ReLU)    |
| Hidden   | 64 → 64 (ReLU)   |
| Output   | 64 → 2 (Q-values)|

**State (4 dimensions):**
- `dino_y_norm` – Dinosaur vertical position
- `dino_vy_norm` – Dinosaur vertical velocity
- `obstacle_dist` – Distance to nearest obstacle (normalized)
- `speed_norm` – Game speed

**Actions (2):**
- `0` = NOOP (do nothing)
- `1` = JUMP

**Reward:**
- Each step: +0.1
- Collision: -1.0

The model learns to jump when obstacles approach. Training uses only cacti; pterodactyls (flying dinosaurs) in the Chromium game are not yet included (can be added later).

---

## Project Structure

```
Chrome_Dino/
├── game/
│   └── env.py           # Pygame environment (state, step, reset)
├── rl/
│   ├── model.py         # DQN network (4→64→64→2)
│   └── dqn_agent.py     # Replay buffer, epsilon-greedy, learning
├── train_dqn.py         # Training script
├── play_trained.py      # Play with trained model in Pygame
├── export_weights.py    # .pt → model_weights.json (for web)
├── checkpoints/         # Trained models (dqn_best.pt included, dqn_ep*.pt created during training)
├── dino_web/            # Simple canvas game + AI (testing)
├── chrome_dino_clone/   # Chromium game clone + DQN integration
│   ├── index.html, index.js, index.css
│   ├── ai.js            # DQN forward pass, state mapping
│   └── model_weights.json
└── RL_PLAN.md           # Detailed architecture and plan
```

---

## Installation

```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1
# Linux/Mac: source venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### 1. Play as human (Pygame)
```bash
python run_game.py
```
SPACE = jump

### 2. Train your own model
```bash
python train_dqn.py --episodes 2000
```

| Parameter     | Default   | Description                    |
|---------------|-----------|--------------------------------|
| `--episodes`  | 1000      | Number of training episodes    |
| `--render`    | True      | Show game during training      |
| `--no-render` | -         | Headless (faster) training     |
| `--save-dir`  | checkpoints | Directory for model checkpoints |
| `--save-every`| 100       | Save every N episodes          |

**Example – fast training:**
```bash
python train_dqn.py --no-render --episodes 2000 --save-every 200
```

Best score is saved to `checkpoints/dqn_best.pt`. Export for web:
```bash
python export_weights.py --model checkpoints/dqn_best.pt --out chrome_dino_clone/model_weights.json
```

### 3. Play with trained model (Pygame)
```bash
python play_trained.py --model checkpoints/dqn_best.pt
```

### 4. Export trained model for web
```bash
python export_weights.py --model checkpoints/dqn_best.pt --out chrome_dino_clone/model_weights.json
```

### 5. Test AI in Chromium game
```bash
cd chrome_dino_clone
python -m http.server 8080
```
Open `http://localhost:8080` in your browser → Press Space to start → AI plays automatically.  
**A** key: Toggle AI / Manual mode.

---

## Technologies

- **Python**: Pygame, PyTorch, NumPy
- **JavaScript**: Vanilla JS, Canvas
- **RL**: DQN (Deep Q-Network), replay buffer, target network, epsilon-greedy

---

## License & Attribution

- This project is licensed under **MIT**.
- The game in `chrome_dino_clone/` is based on [wayou/t-rex-runner](https://github.com/wayou/t-rex-runner) (Chromium source, BSD-3-Clause). The original LICENSE file is preserved.

---

## Future Improvements

- [ ] Add pterodactyls (flying dinosaurs) and train with duck action
- [ ] Extend state with obstacle type and height parameters
- [ ] Try other algorithms (PPO, A3C)
