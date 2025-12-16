# Browser Game AI - Quick Start Guide

## 🚀 Quick Setup (5 minutes)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**GPU Support (Optional, for faster training):**

```bash
# Install PyTorch with CUDA support first
# Visit: https://pytorch.org/get-started/locally/
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. Configure Screen Region

**Option A: Interactive Setup (Recommended)**

```bash
python setup_screen_region.py
```

**Option B: Manual Setup**

1. Open `config.py`
2. Edit `SCREEN_REGION` with your game window coordinates

### 3. Verify Setup

```bash
python verify_setup.py
```

This checks that everything is working correctly.

### 4. Test Components

**Test screen capture:**

```bash
python -c "from env.screen_capture import test_screen_capture; test_screen_capture()"
```

**Test input controller (will press keys!):**

```bash
python -c "from env.input_controller import test_input_controller; test_input_controller()"
```

**Test environment:**

```bash
python -c "from env.browser_env import test_environment; test_environment()"
```

### 5. Create Game-Over Template (Optional)

If using template matching for game-over detection:

1. Play your game until the game-over screen shows
2. Run:

```bash
python -c "from env.reward import create_game_over_template; create_game_over_template()"
```

### 6. Start Training!

```bash
python train.py
```

**Monitor training:**

```bash
tensorboard --logdir logs
```

Then open: http://localhost:6006

### 7. Run Trained Agent

```bash
python play.py --model models/ppo_browser_runner_final.zip
```

---

## 🎯 Training Tips

### For Best Results:

1. **Train longer**: 1M steps is minimum, 5M+ is recommended
2. **Consistent environment**: Keep game settings, browser zoom, etc. the same
3. **Good game-over detection**: Tune detection thresholds if agent doesn't reset properly
4. **Reward shaping**: Modify reward logic in `env/reward.py` for your specific game

### Hyperparameter Tuning:

Edit `config.py`:

- Increase `TOTAL_TIMESTEPS` for longer training
- Adjust `LEARNING_RATE` if training is unstable
- Modify `ENT_COEF` to control exploration

---

## 🐛 Troubleshooting

### Screen capture not working?

- Check `SCREEN_REGION` in `config.py`
- Run `python setup_screen_region.py` to reconfigure
- Check `debug/test_raw.png` to see what's being captured

### Game-over not detected?

- Edit `env/reward.py` detection thresholds
- Create game-over template: see step 5 above
- Try different detection methods in `config.py`

### Agent performs poorly?

- Train longer (5M+ steps)
- Check if actions match your game controls
- Verify FPS is consistent
- Review reward function in `env/reward.py`

### Import errors?

- Run `pip install -r requirements.txt`
- Check Python version (3.8+ required)

---

## 📚 Documentation

- Full documentation: See `README.md`
- Configuration options: See `config.py`
- API reference: See docstrings in each module

---

## 🎮 Example Workflow

```bash
# 1. Setup (one time)
pip install -r requirements.txt
python setup_screen_region.py
python verify_setup.py

# 2. Optional: Create game-over template
python -c "from env.reward import create_game_over_template; create_game_over_template()"

# 3. Train (multiple times, increasing steps)
python train.py --timesteps 1000000    # Quick test
python train.py --timesteps 5000000    # Serious training

# 4. Monitor training (in separate terminal)
tensorboard --logdir logs

# 5. Play trained model
python play.py --model models/ppo_browser_runner_final.zip

# 6. Benchmark performance
python play.py --model models/ppo_browser_runner_final.zip --benchmark --episodes 100
```

---

**Ready to train? Run `python train.py` and watch your AI learn to play!** 🚀
