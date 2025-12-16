"""
config.py

Central configuration for the browser game RL agent.
All hyperparameters, screen settings, and key mappings are defined here.

This modular approach allows easy tuning without changing core logic.
"""

import os

# ============================================================================
# SCREEN CAPTURE SETTINGS
# ============================================================================

# Screen region to capture (in pixels)
# You MUST configure this based on your browser window position
# Use a screenshot tool to find the exact coordinates of your game window
SCREEN_REGION = {
    "top": 100,      # Y position of top-left corner
    "left": 200,     # X position of top-left corner  
    "width": 800,    # Game window width
    "height": 600    # Game window height
}

# Preprocessed frame dimensions (standard for visual RL)
# 84x84 is the standard size from DQN/Atari papers
FRAME_WIDTH = 84
FRAME_HEIGHT = 84

# Number of frames to stack (provides temporal/motion information)
# Stacking frames allows the agent to infer velocity and direction
FRAME_STACK = 4

# Target FPS for environment step (controls agent speed)
# Lower FPS = slower but more stable training
# Higher FPS = faster but may miss visual cues
TARGET_FPS = 30

# ============================================================================
# ACTION SPACE CONFIGURATION
# ============================================================================

# Mapping from discrete action indices to keyboard keys
# Action 0 is always NOOP (no operation)
# Customize based on your game's controls
ACTION_KEYS = {
    0: None,        # NOOP - do nothing
    1: 'up',        # Jump (or move up)
    2: 'down',      # Slide/duck (or move down)
    3: 'left',      # Move left
    4: 'right'      # Move right
}

# Number of discrete actions (must match ACTION_KEYS length)
NUM_ACTIONS = len(ACTION_KEYS)

# Key press duration in seconds (simulates human-like input)
# Shorter = more responsive, longer = more stable for some games
KEY_PRESS_DURATION = 0.05

# Action repeat: how many frames to hold each action
# Higher values reduce temporal resolution but improve exploration
ACTION_REPEAT = 1

# ============================================================================
# REWARD & GAME-OVER DETECTION
# ============================================================================

# Reward per frame survived (encourages staying alive)
SURVIVAL_REWARD = 1.0

# Bonus reward for score increase (if detectable)
# Set to 0 if your game doesn't show score or you can't detect it
SCORE_BONUS_MULTIPLIER = 0.1

# Game-over detection method: 'template', 'pixel_change', 'hybrid'
# - 'template': Match against a game-over screen template
# - 'pixel_change': Detect sudden large changes (scene reset)
# - 'hybrid': Use both methods
GAME_OVER_DETECTION_METHOD = 'hybrid'

# Template matching threshold (0-1, higher = stricter)
# Only used if GAME_OVER_DETECTION_METHOD includes template matching
TEMPLATE_MATCH_THRESHOLD = 0.7

# Pixel change threshold for detecting scene reset (0-1)
# If more than this fraction of pixels change drastically, assume game over
PIXEL_CHANGE_THRESHOLD = 0.5

# Path to game-over template image (if using template matching)
# You should screenshot the game-over screen and save it here
GAME_OVER_TEMPLATE_PATH = "assets/game_over_template.png"

# Maximum episode length (steps) before force-reset
# Prevents infinite episodes if game-over detection fails
MAX_EPISODE_STEPS = 10000

# ============================================================================
# PPO HYPERPARAMETERS (Stable-Baselines3)
# ============================================================================

# Total training timesteps (frames seen by agent)
# 1M is a good starting point, 5M+ for serious training
TOTAL_TIMESTEPS = 1_000_000

# PPO learning rate
# Standard value, can be reduced for more stable learning
LEARNING_RATE = 3e-4

# Number of steps to collect before each policy update
# Larger = more stable gradients but slower updates
N_STEPS = 2048

# Minibatch size for gradient updates
# Must divide N_STEPS evenly (N_STEPS / BATCH_SIZE should be an integer)
BATCH_SIZE = 64

# Number of epochs per update (how many times to reuse collected data)
N_EPOCHS = 10

# Discount factor (gamma) - how much to value future rewards
# 0.99 is standard for episodic tasks
GAMMA = 0.99

# GAE lambda - balances bias/variance in advantage estimation
GAE_LAMBDA = 0.95

# PPO clipping range - limits policy updates
CLIP_RANGE = 0.2

# Entropy coefficient - encourages exploration
# Higher = more random actions (more exploration)
# Lower = more deterministic (more exploitation)
ENT_COEF = 0.01

# Value function coefficient - weight of value loss in total loss
VF_COEF = 0.5

# Max gradient norm for clipping (prevents exploding gradients)
MAX_GRAD_NORM = 0.5

# ============================================================================
# NEURAL NETWORK ARCHITECTURE
# ============================================================================

# CNN feature extractor configuration (passed to Stable-Baselines3)
# This is the standard architecture from Nature DQN paper
POLICY_KWARGS = {
    "features_extractor_kwargs": {
        "features_dim": 512  # Size of the final feature vector
    }
}

# Whether to normalize observations (usually False for image inputs)
NORMALIZE_OBSERVATIONS = False

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Random seed for reproducibility
# Set to None for non-deterministic behavior
RANDOM_SEED = 42

# Device: 'auto', 'cpu', 'cuda', or 'cuda:0'
# 'auto' will use GPU if available
DEVICE = 'auto'

# Verbose level for Stable-Baselines3 (0=none, 1=info, 2=debug)
VERBOSE = 1

# Save frequency (save model every N timesteps)
SAVE_FREQ = 100_000

# Directory to save models
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Directory to save TensorBoard logs
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# Model filename prefix
MODEL_NAME = "ppo_browser_runner"

# ============================================================================
# INFERENCE/PLAY CONFIGURATION  
# ============================================================================

# Whether to render during inference (show captured frames)
RENDER_DURING_PLAY = True

# Number of episodes to run during inference
PLAY_EPISODES = 5

# Delay between actions during play (seconds, for human observation)
# Set to 0 for maximum speed
PLAY_DELAY = 0.0

# ============================================================================
# DEBUG/DEVELOPMENT SETTINGS
# ============================================================================

# Enable debug mode (saves frames, extra logging)
DEBUG_MODE = False

# Directory for debug outputs (saved frames, etc.)
DEBUG_DIR = "debug"
if DEBUG_MODE:
    os.makedirs(DEBUG_DIR, exist_ok=True)

# Save frames during training (warning: can slow down training)
SAVE_FRAMES_DURING_TRAINING = False

# Print detailed info every N steps
DEBUG_PRINT_FREQUENCY = 100

# ============================================================================
# VALIDATION
# ============================================================================

def validate_config():
    """
    Validates configuration parameters to catch common mistakes.
    Called automatically when config is imported.
    """
    assert FRAME_WIDTH > 0 and FRAME_HEIGHT > 0, "Frame dimensions must be positive"
    assert FRAME_STACK >= 1, "Frame stack must be at least 1"
    assert NUM_ACTIONS > 0, "Must have at least one action"
    assert len(ACTION_KEYS) == NUM_ACTIONS, "ACTION_KEYS length must match NUM_ACTIONS"
    assert 0 in ACTION_KEYS, "Action 0 (NOOP) must be defined"
    assert BATCH_SIZE <= N_STEPS, "BATCH_SIZE must be <= N_STEPS"
    assert N_STEPS % BATCH_SIZE == 0, "N_STEPS must be divisible by BATCH_SIZE"
    assert 0 < GAMMA <= 1, "GAMMA must be in (0, 1]"
    assert 0 <= GAE_LAMBDA <= 1, "GAE_LAMBDA must be in [0, 1]"
    assert LEARNING_RATE > 0, "LEARNING_RATE must be positive"
    assert TARGET_FPS > 0, "TARGET_FPS must be positive"
    
    print("✓ Configuration validated successfully")

# Auto-validate on import
validate_config()


