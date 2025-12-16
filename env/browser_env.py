"""
browser_env.py

Gymnasium-compatible environment for browser-based endless runner games.

This is the core RL environment that:
1. Captures screen observations
2. Sends keyboard actions to the game
3. Detects game-over and calculates rewards
4. Manages episode resets

The environment follows the Gymnasium (formerly OpenAI Gym) API,
making it compatible with Stable-Baselines3 and other RL libraries.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import time
from typing import Tuple, Dict, Any, Optional
from collections import deque

from env.screen_capture import ScreenCapture
from env.input_controller import InputController
from env.reward import GameOverDetector, RewardCalculator, ScoreDetector
import config


class BrowserRunnerEnv(gym.Env):
    """
    Gymnasium environment for browser-based endless runner game.
    
    Observation space: Box(0, 1, shape=(84, 84, 4), dtype=float32)
        - 4 stacked grayscale frames (84x84 each)
        - Normalized to [0, 1]
    
    Action space: Discrete(5)
        - 0: NOOP
        - 1: Jump/Up
        - 2: Slide/Down
        - 3: Move left
        - 4: Move right
    
    Reward: Continuous, based on survival time and optional score
    """
    
    metadata = {'render_modes': ['human'], 'render_fps': 30}
    
    def __init__(self, render_mode: Optional[str] = None):
        """
        Initialize the environment.
        
        Args:
            render_mode: If 'human', displays captured frames in window
        """
        super().__init__()
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(config.NUM_ACTIONS)
        
        # Observation: 4 stacked 84x84 grayscale frames
        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(config.FRAME_HEIGHT, config.FRAME_WIDTH, config.FRAME_STACK),
            dtype=np.float32
        )
        
        # Initialize components
        self.screen_capture = ScreenCapture()
        self.input_controller = InputController()
        self.game_over_detector = GameOverDetector()
        self.reward_calculator = RewardCalculator()
        self.score_detector = ScoreDetector(use_ocr=False)  # OCR disabled by default
        
        # Frame stacking (stores last N frames)
        self.frame_stack = deque(maxlen=config.FRAME_STACK)
        
        # Episode tracking
        self.episode_step = 0
        self.episode_reward = 0.0
        self.episode_count = 0
        self.total_steps = 0
        
        # Timing (for consistent FPS)
        self.target_step_time = 1.0 / config.TARGET_FPS
        self.last_step_time = time.time()
        
        # Rendering
        self.render_mode = render_mode
        self.window_name = "Browser Runner Agent View"
        
        # Statistics
        self.stats = {
            'episode_lengths': [],
            'episode_rewards': [],
            'total_steps': 0
        }
        
        print("[BrowserRunnerEnv] Environment initialized")
        print(f"  Observation space: {self.observation_space.shape}")
        print(f"  Action space: {self.action_space.n}")
        print(f"  Target FPS: {config.TARGET_FPS}")
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to start a new episode.
        
        Args:
            seed: Random seed (for reproducibility)
            options: Additional options
        
        Returns:
            observation: Initial stacked frames
            info: Dictionary with auxiliary information
        """
        # Set random seed if provided
        if seed is not None:
            super().reset(seed=seed)
            np.random.seed(seed)
        
        # Save episode statistics
        if self.episode_step > 0:
            self.stats['episode_lengths'].append(self.episode_step)
            self.stats['episode_rewards'].append(self.episode_reward)
        
        # Reset episode counters
        self.episode_step = 0
        self.episode_reward = 0.0
        self.episode_count += 1
        
        # Reset components
        self.input_controller.reset()
        self.game_over_detector.reset()
        self.reward_calculator.reset_episode()
        
        # Wait for game to restart (user might need to manually restart)
        # In practice, you might want to automate this by pressing a restart key
        if self.episode_count > 1:
            print(f"\n[Episode {self.episode_count}] Waiting for game restart...")
            time.sleep(1.0)  # Give time for game to reset
            
            # Optionally: press a key to restart (e.g., space or enter)
            # self.input_controller.execute_key('space')
            # time.sleep(0.5)
        
        # Initialize frame stack with current frames
        self._init_frame_stack()
        
        # Get initial observation
        observation = self._get_observation()
        
        # Info dictionary
        info = {
            'episode': self.episode_count,
            'total_steps': self.total_steps
        }
        
        print(f"[Episode {self.episode_count}] Started")
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Integer action (0-4)
        
        Returns:
            observation: Next stacked frames
            reward: Reward value
            terminated: Whether episode ended (game over)
            truncated: Whether episode was truncated (max steps)
            info: Additional information
        """
        # Execute action
        action_success = self.input_controller.execute_action(action)
        
        # Wait for action to take effect (maintain consistent FPS)
        self._wait_for_next_step()
        
        # Capture new frame
        frame = self.screen_capture.capture()
        self.frame_stack.append(frame)
        
        # Get observation
        observation = self._get_observation()
        
        # Detect game over
        game_over = self.game_over_detector.detect(frame)
        
        # Detect score change (if implemented)
        score_delta = 0
        # score_delta = self.score_detector.get_score_delta()
        
        # Calculate reward
        reward = self.reward_calculator.calculate_reward(game_over, score_delta)
        
        # Update counters
        self.episode_step += 1
        self.episode_reward += reward
        self.total_steps += 1
        
        # Episode termination
        terminated = game_over
        truncated = self.episode_step >= config.MAX_EPISODE_STEPS
        
        # Info dictionary
        info = {
            'episode_step': self.episode_step,
            'episode_reward': self.episode_reward,
            'action': action,
            'game_over': game_over,
            'total_steps': self.total_steps
        }
        
        # Print progress periodically
        if config.DEBUG_MODE and self.episode_step % config.DEBUG_PRINT_FREQUENCY == 0:
            print(f"  Step {self.episode_step}: action={action}, reward={reward:.2f}, cumulative={self.episode_reward:.2f}")
        
        # Episode end logging
        if terminated or truncated:
            reason = "game over" if terminated else "max steps"
            print(f"[Episode {self.episode_count}] Ended ({reason}): {self.episode_step} steps, {self.episode_reward:.2f} reward")
        
        # Render if enabled
        if self.render_mode == 'human':
            self.render()
        
        return observation, reward, terminated, truncated, info
    
    def _init_frame_stack(self):
        """Initialize frame stack with current frames."""
        self.frame_stack.clear()
        
        # Capture initial frames
        for _ in range(config.FRAME_STACK):
            frame = self.screen_capture.capture()
            self.frame_stack.append(frame)
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation (stacked frames).
        
        Returns:
            np.ndarray: Shape (84, 84, 4) - 4 stacked frames
        """
        # Stack frames along last dimension
        # Each frame is (84, 84), stacked becomes (84, 84, 4)
        observation = np.stack(self.frame_stack, axis=-1)
        
        return observation.astype(np.float32)
    
    def _wait_for_next_step(self):
        """
        Wait to maintain consistent FPS.
        
        This ensures the environment runs at TARGET_FPS, making
        training more stable and reproducible.
        """
        current_time = time.time()
        elapsed = current_time - self.last_step_time
        
        # If we're running too fast, wait
        if elapsed < self.target_step_time:
            time.sleep(self.target_step_time - elapsed)
        
        self.last_step_time = time.time()
    
    def render(self):
        """
        Render the environment (display captured frames).
        
        Shows the current observation in a window.
        Only works if render_mode='human'.
        """
        if self.render_mode != 'human':
            return
        
        try:
            import cv2
            
            # Get current frame (last in stack)
            frame = self.frame_stack[-1]
            
            # Convert from [0, 1] to [0, 255]
            frame_display = (frame * 255).astype(np.uint8)
            
            # Resize for better visibility (84x84 is small)
            frame_display = cv2.resize(frame_display, (420, 420), interpolation=cv2.INTER_NEAREST)
            
            # Add text overlay with info
            cv2.putText(frame_display, f"Episode: {self.episode_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame_display, f"Step: {self.episode_step}", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame_display, f"Reward: {self.episode_reward:.1f}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Display
            cv2.imshow(self.window_name, frame_display)
            cv2.waitKey(1)  # Required for OpenCV window to update
            
        except Exception as e:
            print(f"[BrowserRunnerEnv] Render error: {e}")
    
    def close(self):
        """
        Clean up resources.
        
        Closes screen capture, input controller, and rendering windows.
        """
        self.screen_capture.close()
        
        if self.render_mode == 'human':
            try:
                import cv2
                cv2.destroyWindow(self.window_name)
            except:
                pass
        
        # Print final statistics
        self._print_stats()
        
        print("[BrowserRunnerEnv] Environment closed")
    
    def _print_stats(self):
        """Print environment statistics."""
        if not self.stats['episode_lengths']:
            return
        
        print("\n" + "=" * 60)
        print("Environment Statistics")
        print("=" * 60)
        print(f"Total episodes: {len(self.stats['episode_lengths'])}")
        print(f"Total steps: {self.total_steps}")
        
        avg_length = np.mean(self.stats['episode_lengths'])
        avg_reward = np.mean(self.stats['episode_rewards'])
        max_length = np.max(self.stats['episode_lengths'])
        max_reward = np.max(self.stats['episode_rewards'])
        
        print(f"\nEpisode length: avg={avg_length:.1f}, max={max_length}")
        print(f"Episode reward: avg={avg_reward:.1f}, max={max_reward:.1f}")
        print("=" * 60 + "\n")
    
    def get_stats(self) -> Dict:
        """Get environment statistics (for logging/analysis)."""
        return {
            'episode_count': self.episode_count,
            'total_steps': self.total_steps,
            'avg_episode_length': np.mean(self.stats['episode_lengths']) if self.stats['episode_lengths'] else 0,
            'avg_episode_reward': np.mean(self.stats['episode_rewards']) if self.stats['episode_rewards'] else 0,
            'max_episode_length': np.max(self.stats['episode_lengths']) if self.stats['episode_lengths'] else 0,
            'max_episode_reward': np.max(self.stats['episode_rewards']) if self.stats['episode_rewards'] else 0
        }


# ============================================================================
# WRAPPER FOR STABLE-BASELINES3
# ============================================================================

class VecFrameStack(gym.Wrapper):
    """
    Frame stacking wrapper (alternative to built-in deque).
    
    This is provided for compatibility but BrowserRunnerEnv already
    handles frame stacking internally. You don't need to use this wrapper.
    """
    
    def __init__(self, env, n_stack=4):
        super().__init__(env)
        self.n_stack = n_stack
        self.frames = deque(maxlen=n_stack)
        
        # Update observation space
        low = np.repeat(env.observation_space.low[..., :1], n_stack, axis=-1)
        high = np.repeat(env.observation_space.high[..., :1], n_stack, axis=-1)
        self.observation_space = spaces.Box(low=low, high=high, dtype=env.observation_space.dtype)
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.n_stack):
            self.frames.append(obs[..., 0])
        return self._get_obs(), info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs[..., 0])
        return self._get_obs(), reward, terminated, truncated, info
    
    def _get_obs(self):
        return np.stack(self.frames, axis=-1)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def test_environment(num_steps: int = 100, render: bool = True):
    """
    Test the environment with random actions.
    
    Run this to verify everything is working:
        python -c "from env.browser_env import test_environment; test_environment()"
    
    Args:
        num_steps: Number of random steps to take
        render: Whether to display frames
    """
    print("=" * 60)
    print("Environment Test")
    print("=" * 60)
    
    # Create environment
    env = BrowserRunnerEnv(render_mode='human' if render else None)
    
    print("\nMake sure your game is running in the browser!")
    print("The agent will take random actions for testing.")
    
    response = input("\nContinue? (y/n): ")
    if response.lower() != 'y':
        print("Test cancelled.")
        env.close()
        return
    
    # Reset environment
    observation, info = env.reset()
    print(f"\nInitial observation shape: {observation.shape}")
    
    # Run random actions
    print(f"\nTaking {num_steps} random steps...")
    
    for step in range(num_steps):
        # Sample random action
        action = env.action_space.sample()
        
        # Execute action
        observation, reward, terminated, truncated, info = env.step(action)
        
        print(f"Step {step+1}/{num_steps}: action={action}, reward={reward:.2f}, done={terminated or truncated}")
        
        # Reset if episode ended
        if terminated or truncated:
            observation, info = env.reset()
    
    # Close environment
    env.close()
    
    print("\n✓ Test complete!")


if __name__ == "__main__":
    # Run test when script is executed directly
    test_environment(num_steps=50, render=True)


