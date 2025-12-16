# Browser Game AI - Black-Box Visual RL Agent

A production-quality **black-box visual reinforcement learning system** that learns to play Unity WebGL endless runner games in a browser using only screen pixels and keyboard input.

## 🎯 Overview

This system trains an AI agent to play browser-based endless runner games **without any access to game internals**. It uses:

- **Vision**: Screen capture → 84×84 grayscale frames (4-frame stack)
- **Actions**: Discrete keyboard inputs (arrow keys)
- **Reward**: Survival time + vision-based game-over detection
- **Algorithm**: PPO (Proximal Policy Optimization) via Stable-Baselines3

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Browser Game (Unity WebGL)            │
│                  ↓ (screen pixels)    ↑ (keyboard)       │
├─────────────────────────────────────────────────────────┤
│  Screen Capture     →    BrowserRunnerEnv    →  Input   │
│  (MSS/OpenCV)            (Gymnasium)             Control │
│                              ↕                 (PyAutoGUI)│
│                         PPO Agent                        │
│                    (Stable-Baselines3)                   │
└─────────────────────────────────────────────────────────┘
```

### Key Constraints

✅ **Completely separate from game** - no Unity integration  
✅ **No ML-Agents, no internal state access**  
✅ **Black-box only** - raw pixels + keyboard + survival time  
✅ **Human-like controls** - PyAutoGUI keyboard simulation

## 📁 Project Structure

```
browser-game-ai/
├── env/
│   ├── browser_env.py        # Gymnasium environment (screen → action → reward)
│   ├── screen_capture.py     # MSS screen capture + preprocessing
│   ├── input_controller.py   # PyAutoGUI keyboard injection
│   └── reward.py             # Vision-based game-over & reward logic
│
├── train.py                  # PPO training loop with SB3
├── play.py                   # Run trained model (inference)
├── config.py                 # Configuration: screen region, keys, FPS, etc.
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🚀 Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Screen Region

1. Open your browser game in Chrome (fullscreen recommended)
2. Take a screenshot or note the game window coordinates
3. Edit `config.py` and set `SCREEN_REGION`:

```python
SCREEN_REGION = {
    "top": 100,    # Y position of top-left corner
    "left": 200,   # X position of top-left corner
    "width": 800,  # Game window width
    "height": 600  # Game window height
}
```

**Tip**: Use a screenshot tool to find exact pixel coordinates.

### 3. Verify Setup

Test screen capture:

```bash
python -c "from env.screen_capture import ScreenCapture; sc = ScreenCapture(); import cv2; cv2.imwrite('test.png', sc.capture_raw()); print('Saved test.png')"
```

## 🎮 Usage

### Training

Start training the PPO agent:

```bash
python train.py
```

**Training parameters** (edit in `config.py`):

- `TOTAL_TIMESTEPS`: Total training steps (default: 1,000,000)
- `LEARNING_RATE`: PPO learning rate (default: 0.0003)
- `N_STEPS`: Steps per update (default: 2048)
- `BATCH_SIZE`: Minibatch size (default: 64)

**Output**:

- Models saved to `models/ppo_browser_runner_<steps>.zip`
- Logs saved to `logs/` (TensorBoard compatible)

**Monitor training**:

```bash
tensorboard --logdir=./logs
```

### Playing (Inference)

Run the trained agent:

```bash
python play.py --model models/ppo_browser_runner_1000000.zip
```

Options:

- `--model PATH`: Path to trained model (required)
- `--episodes N`: Number of episodes to run (default: 5)
- `--render`: Display captured frames in window

## 🎯 How It Works

### 1. Screen Capture (`screen_capture.py`)

- Captures game window using MSS (ultra-fast)
- Converts to grayscale
- Resizes to 84×84 using OpenCV
- Normalizes pixel values to [0, 1]

### 2. Input Control (`input_controller.py`)

- Maps discrete actions to keyboard keys:
  - 0: NOOP (no operation)
  - 1: UP (jump)
  - 2: DOWN (slide)
  - 3: LEFT (move left)
  - 4: RIGHT (move right)
- Uses PyAutoGUI for human-like key presses
- Configurable key press duration

### 3. Reward & Game-Over Detection (`reward.py`)

**Reward signal**:

- +1 for every frame survived
- Bonus for score increase (if detectable)
- 0 on game over

**Game-over detection** (vision-based):

- **Method 1**: Template matching for "Game Over" text
- **Method 2**: Detect sudden large change in screen (scene reset)
- **Method 3**: Check if specific region becomes static (no movement)

You can customize detection in `reward.py` based on your game's visuals.

### 4. Gymnasium Environment (`browser_env.py`)

Implements standard Gym API:

```python
env = BrowserRunnerEnv()
obs, info = env.reset()

for step in range(1000):
    action = agent.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()
```

**Observation space**: `Box(0, 1, shape=(84, 84, 4))` - 4 stacked grayscale frames  
**Action space**: `Discrete(5)` - 5 possible actions  
**Reward range**: `[0, inf)` - survival time + bonuses

### 5. PPO Training (`train.py`)

- Uses Stable-Baselines3's PPO implementation
- Frame stacking wrapper (4 frames)
- Automatic model checkpointing every 100k steps
- Logging for TensorBoard visualization
- Resume training from checkpoint support

## 🛠️ Customization

### Change Action Mapping

Edit `config.py`:

```python
ACTION_KEYS = {
    0: None,        # NOOP
    1: 'space',     # Jump (instead of 'up')
    2: 'down',      # Slide
    3: 'left',      # Move left
    4: 'right'      # Move right
}
```

### Adjust Game-Over Detection

Edit `env/reward.py` → `GameOverDetector` class:

1. **Template matching**: Provide screenshot of game-over screen
2. **Pixel change threshold**: Adjust sensitivity
3. **Region-specific checks**: Monitor score area for reset

### Tune PPO Hyperparameters

Edit `config.py`:

```python
PPO_PARAMS = {
    'learning_rate': 0.0003,
    'n_steps': 2048,
    'batch_size': 64,
    'n_epochs': 10,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.01,
    'vf_coef': 0.5,
}
```

## 📊 Performance Tips

1. **Screen capture optimization**:

   - Use smallest possible screen region
   - Ensure game runs at consistent FPS
   - Close unnecessary applications

2. **Training speed**:

   - Use GPU if available (install `torch` with CUDA)
   - Reduce `N_STEPS` for faster updates
   - Use frame skipping if game is too fast

3. **Sample efficiency**:
   - Increase `TOTAL_TIMESTEPS` (2-5M recommended)
   - Use curriculum learning (start with easier levels)
   - Shape rewards (e.g., distance traveled, coins collected)

## 🐛 Troubleshooting

**Game-over not detected**:

- Check `reward.py` detection logic
- Add debug prints to see captured frames
- Adjust threshold values

**Agent performs poorly**:

- Train longer (5M+ steps)
- Check if screen capture is working correctly
- Verify action mapping matches game controls
- Ensure consistent FPS during training

**Screen capture lag**:

- Reduce screen region size
- Use MSS instead of OpenCV capture
- Close browser extensions

## 📝 Technical Details

**Why 84×84 grayscale?**

- Standard in visual RL (DQN paper, Atari benchmarks)
- Reduces computational cost while preserving spatial features
- Grayscale sufficient for most game mechanics

**Why frame stacking (4 frames)?**

- Provides temporal information (velocity, direction)
- Helps agent understand motion without RNN
- Standard practice in visual RL

**Why PPO?**

- Sample efficient for continuous training
- Stable and robust
- Works well with visual inputs
- Industry standard for game AI

## 📚 References

- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Gymnasium API](https://gymnasium.farama.org/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [Playing Atari with Deep RL](https://www.nature.com/articles/nature14236)

## 🔒 License

MIT License - Feel free to use for your projects.

## 🤝 Contributing

This is a template project. Customize it for your specific game and share improvements!

---

**Happy Training! 🚀**
