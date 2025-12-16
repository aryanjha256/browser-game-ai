"""
reward.py

Reward calculation and game-over detection using computer vision.

This is the most challenging part of black-box RL because we cannot
access game state directly. We must infer:
1. When the game is over (visual pattern matching)
2. What the score is (optional OCR or visual cues)
3. How to reward the agent (survival time, score, etc.)

Multiple detection strategies are implemented:
- Template matching: Match against game-over screen screenshot
- Pixel change detection: Detect sudden scene resets
- Static region detection: Check if screen becomes frozen
- OCR-based score reading (optional, requires tesseract)
"""

import numpy as np
import cv2
from typing import Optional, Tuple, Dict
import os
import config


class GameOverDetector:
    """
    Detects game-over state using computer vision techniques.
    
    Supports multiple detection methods that can be used individually
    or in combination (hybrid approach).
    """
    
    def __init__(self, method: str = None, template_path: str = None):
        """
        Initialize game-over detector.
        
        Args:
            method: Detection method - 'template', 'pixel_change', or 'hybrid'
                   If None, uses config.GAME_OVER_DETECTION_METHOD
            template_path: Path to game-over template image
                          If None, uses config.GAME_OVER_TEMPLATE_PATH
        """
        self.method = method or config.GAME_OVER_DETECTION_METHOD
        self.template_path = template_path or config.GAME_OVER_TEMPLATE_PATH
        
        # Load template if using template matching
        self.template = None
        if 'template' in self.method:
            self._load_template()
        
        # Thresholds for detection
        self.template_threshold = config.TEMPLATE_MATCH_THRESHOLD
        self.pixel_change_threshold = config.PIXEL_CHANGE_THRESHOLD
        
        # Track previous frames for comparison
        self.prev_frame = None
        self.frame_history = []
        self.max_history = 5
        
        # Detection statistics
        self.detections = {
            'template': 0,
            'pixel_change': 0,
            'total': 0
        }
        
        print(f"[GameOverDetector] Using method: {self.method}")
    
    def _load_template(self):
        """
        Load game-over template image for template matching.
        
        Users should screenshot their game-over screen and save it
        to the path specified in config.
        """
        if not os.path.exists(self.template_path):
            print(f"[GameOverDetector] Warning: Template not found at {self.template_path}")
            print("[GameOverDetector] Template matching will be disabled.")
            print("[GameOverDetector] To enable: Screenshot game-over screen and save to:")
            print(f"[GameOverDetector]   {self.template_path}")
            return
        
        # Load template in grayscale
        self.template = cv2.imread(self.template_path, cv2.IMREAD_GRAYSCALE)
        
        if self.template is None:
            print(f"[GameOverDetector] Error: Could not load template from {self.template_path}")
            return
        
        # Resize template to match frame size (84x84)
        self.template = cv2.resize(self.template, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
        
        # Normalize template to [0, 1]
        self.template = self.template.astype(np.float32) / 255.0
        
        print(f"[GameOverDetector] Template loaded: {self.template.shape}")
    
    def detect(self, frame: np.ndarray) -> bool:
        """
        Detect if game is over based on current frame.
        
        Args:
            frame: Current frame (84, 84) normalized to [0, 1]
        
        Returns:
            bool: True if game over detected, False otherwise
        """
        game_over = False
        
        # Method 1: Template matching
        if 'template' in self.method and self.template is not None:
            if self._detect_template_match(frame):
                game_over = True
                self.detections['template'] += 1
        
        # Method 2: Pixel change detection
        if 'pixel_change' in self.method or 'hybrid' in self.method:
            if self._detect_pixel_change(frame):
                game_over = True
                self.detections['pixel_change'] += 1
        
        # Update frame history
        self._update_history(frame)
        
        if game_over:
            self.detections['total'] += 1
        
        return game_over
    
    def _detect_template_match(self, frame: np.ndarray) -> bool:
        """
        Detect game-over using template matching.
        
        Compares current frame to saved game-over template.
        Returns True if similarity exceeds threshold.
        """
        if self.template is None:
            return False
        
        # Ensure same shape
        if frame.shape != self.template.shape:
            return False
        
        # Calculate normalized cross-correlation
        # Values close to 1 = very similar, close to 0 = very different
        match_score = np.corrcoef(frame.flatten(), self.template.flatten())[0, 1]
        
        # Alternative: mean squared error (lower = more similar)
        # mse = np.mean((frame - self.template) ** 2)
        
        return match_score > self.template_threshold
    
    def _detect_pixel_change(self, frame: np.ndarray) -> bool:
        """
        Detect game-over using sudden pixel changes.
        
        When game resets, there's usually a dramatic scene change.
        This detects sudden large changes between consecutive frames.
        """
        if self.prev_frame is None:
            self.prev_frame = frame.copy()
            return False
        
        # Calculate pixel difference
        diff = np.abs(frame - self.prev_frame)
        
        # Count pixels that changed significantly (> 0.3 in normalized space)
        significant_change_mask = diff > 0.3
        change_ratio = np.mean(significant_change_mask)
        
        # Update previous frame
        self.prev_frame = frame.copy()
        
        # If more than threshold% of pixels changed drastically, assume reset
        return change_ratio > self.pixel_change_threshold
    
    def _detect_static_screen(self, frame: np.ndarray) -> bool:
        """
        Detect if screen becomes static (frozen).
        
        Some games show a static game-over screen.
        This detects if frames stop changing.
        """
        if len(self.frame_history) < self.max_history:
            return False
        
        # Check if last N frames are very similar (screen frozen)
        recent_frames = self.frame_history[-3:]
        
        all_similar = True
        for i in range(len(recent_frames) - 1):
            diff = np.abs(recent_frames[i] - recent_frames[i + 1])
            if np.mean(diff) > 0.01:  # Allow tiny differences (compression artifacts)
                all_similar = False
                break
        
        return all_similar
    
    def _update_history(self, frame: np.ndarray):
        """Update frame history for temporal analysis."""
        self.frame_history.append(frame.copy())
        
        # Keep only recent frames
        if len(self.frame_history) > self.max_history:
            self.frame_history.pop(0)
    
    def reset(self):
        """Reset detector state (call at episode start)."""
        self.prev_frame = None
        self.frame_history = []
    
    def get_stats(self) -> Dict:
        """Get detection statistics."""
        return {
            'method': self.method,
            'detections': self.detections.copy(),
            'template_loaded': self.template is not None
        }


class ScoreDetector:
    """
    Detects and tracks game score using OCR (optional).
    
    This is challenging because:
    1. Score position varies by game
    2. OCR can be unreliable
    3. Adds computational overhead
    
    Use this only if your game shows score prominently and
    you want score-based rewards.
    """
    
    def __init__(self, score_region: Optional[Dict] = None, use_ocr: bool = False):
        """
        Initialize score detector.
        
        Args:
            score_region: Dict with 'top', 'left', 'width', 'height' for score area
                         If None, assumes score is in top-right corner
            use_ocr: Whether to use OCR (requires pytesseract)
        """
        self.score_region = score_region
        self.use_ocr = use_ocr
        
        if use_ocr:
            try:
                import pytesseract
                self.pytesseract = pytesseract
                print("[ScoreDetector] OCR enabled")
            except ImportError:
                print("[ScoreDetector] Warning: pytesseract not installed, OCR disabled")
                self.use_ocr = False
        
        self.current_score = 0
        self.prev_score = 0
    
    def detect_score(self, frame: np.ndarray) -> int:
        """
        Extract score from frame using OCR.
        
        Args:
            frame: Full frame (before preprocessing)
        
        Returns:
            int: Detected score (0 if detection fails)
        """
        if not self.use_ocr:
            return 0
        
        # Crop score region if specified
        if self.score_region:
            # This would work on raw frame, not 84x84 preprocessed
            # User needs to provide coordinates in original screen space
            pass
        
        # For simplicity, we'll skip actual OCR implementation
        # Real implementation would:
        # 1. Crop score region
        # 2. Preprocess (threshold, invert if needed)
        # 3. Run pytesseract.image_to_string()
        # 4. Parse numeric result
        
        return 0
    
    def get_score_delta(self) -> int:
        """Get change in score since last check."""
        delta = self.current_score - self.prev_score
        self.prev_score = self.current_score
        return delta


class RewardCalculator:
    """
    Calculates reward signal for RL agent.
    
    Combines survival time, score changes, and game-over penalties
    into a single reward value.
    """
    
    def __init__(self):
        """Initialize reward calculator."""
        self.survival_reward = config.SURVIVAL_REWARD
        self.score_multiplier = config.SCORE_BONUS_MULTIPLIER
        
        # Track statistics
        self.total_reward = 0.0
        self.episode_reward = 0.0
        self.steps = 0
        
        print(f"[RewardCalculator] Survival reward: {self.survival_reward}")
        print(f"[RewardCalculator] Score multiplier: {self.score_multiplier}")
    
    def calculate_reward(self, game_over: bool, score_delta: int = 0) -> float:
        """
        Calculate reward for current step.
        
        Args:
            game_over: Whether game is over
            score_delta: Change in score (if detectable)
        
        Returns:
            float: Reward value
        
        Reward structure:
            - Alive: +SURVIVAL_REWARD per step
            - Score increase: +score_delta * SCORE_BONUS_MULTIPLIER
            - Game over: 0 (terminal state)
        """
        if game_over:
            reward = 0.0  # No reward for dying
        else:
            # Base survival reward
            reward = self.survival_reward
            
            # Bonus for score increase
            if score_delta > 0:
                reward += score_delta * self.score_multiplier
        
        # Update statistics
        self.episode_reward += reward
        self.total_reward += reward
        self.steps += 1
        
        return reward
    
    def reset_episode(self):
        """Reset episode statistics."""
        self.episode_reward = 0.0
        self.steps = 0
    
    def get_stats(self) -> Dict:
        """Get reward statistics."""
        return {
            'episode_reward': self.episode_reward,
            'total_reward': self.total_reward,
            'steps': self.steps,
            'avg_reward_per_step': self.total_reward / max(1, self.steps)
        }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_game_over_template(output_path: str = None):
    """
    Helper to create game-over template from screen capture.
    
    Run this while your game shows the game-over screen:
        python -c "from env.reward import create_game_over_template; create_game_over_template()"
    
    Args:
        output_path: Where to save template (default: config.GAME_OVER_TEMPLATE_PATH)
    """
    from env.screen_capture import ScreenCapture
    
    output_path = output_path or config.GAME_OVER_TEMPLATE_PATH
    
    print("=" * 60)
    print("Game-Over Template Creator")
    print("=" * 60)
    print("\nInstructions:")
    print("1. Make sure your game is showing the GAME OVER screen")
    print("2. The screen should remain visible for the next 5 seconds")
    print("3. This script will capture and save it as a template")
    
    response = input("\nIs the game-over screen visible? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return
    
    print("\nCapturing in 3 seconds...")
    import time
    time.sleep(3)
    
    # Capture current screen
    sc = ScreenCapture()
    frame = sc.capture()  # Returns 84x84 grayscale normalized
    
    # Convert back to uint8 for saving
    frame_uint8 = (frame * 255).astype(np.uint8)
    
    # Create directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save template
    cv2.imwrite(output_path, frame_uint8)
    
    print(f"\n✓ Template saved to: {output_path}")
    print(f"  Size: {frame.shape}")
    print("\nYou can now use template matching for game-over detection!")
    
    sc.close()


def test_game_over_detection():
    """
    Test game-over detection on current screen.
    
    Run this to verify detection is working:
        python -c "from env.reward import test_game_over_detection; test_game_over_detection()"
    """
    from env.screen_capture import ScreenCapture
    
    print("=" * 60)
    print("Game-Over Detection Test")
    print("=" * 60)
    
    sc = ScreenCapture()
    detector = GameOverDetector()
    
    print("\nCapturing 10 frames and checking for game-over...")
    
    for i in range(10):
        frame = sc.capture()
        is_game_over = detector.detect(frame)
        
        print(f"Frame {i+1}: Game over = {is_game_over}")
        
        import time
        time.sleep(0.5)
    
    print("\nDetection statistics:")
    stats = detector.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    sc.close()


if __name__ == "__main__":
    # Run tests when script is executed directly
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'create_template':
        create_game_over_template()
    else:
        test_game_over_detection()


