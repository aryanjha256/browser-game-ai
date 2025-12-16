"""
env package

Browser game environment components:
- ScreenCapture: Screen capture and preprocessing
- InputController: Keyboard/mouse control
- GameOverDetector: Vision-based game-over detection
- RewardCalculator: Reward calculation
- BrowserRunnerEnv: Main Gymnasium environment
"""

from env.screen_capture import ScreenCapture
from env.input_controller import InputController, SwipeController
from env.reward import GameOverDetector, RewardCalculator, ScoreDetector
from env.browser_env import BrowserRunnerEnv

__all__ = [
    'ScreenCapture',
    'InputController',
    'SwipeController',
    'GameOverDetector',
    'RewardCalculator',
    'ScoreDetector',
    'BrowserRunnerEnv'
]

__version__ = '1.0.0'
