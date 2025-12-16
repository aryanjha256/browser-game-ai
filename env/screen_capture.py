"""
screen_capture.py

Screen capture module using MSS (ultra-fast screen grabbing) and OpenCV.

This module handles:
1. Capturing the game window from screen
2. Converting to grayscale
3. Resizing to 84x84
4. Normalizing pixel values

MSS is chosen over other methods because:
- Fastest screen capture library in Python
- Cross-platform (Windows, Linux, macOS)
- Low CPU usage
- Direct NumPy array output
"""

import numpy as np
import cv2
import mss
from typing import Tuple, Dict
import config


class ScreenCapture:
    """
    Handles screen capture and preprocessing for RL agent.
    
    Captures a specific region of the screen, converts to grayscale,
    resizes to standard RL dimensions (84x84), and normalizes.
    """
    
    def __init__(self, screen_region: Dict[str, int] = None):
        """
        Initialize screen capture.
        
        Args:
            screen_region: Dict with keys 'top', 'left', 'width', 'height'
                          If None, uses config.SCREEN_REGION
        """
        self.screen_region = screen_region or config.SCREEN_REGION
        
        # Validate screen region
        required_keys = ['top', 'left', 'width', 'height']
        for key in required_keys:
            if key not in self.screen_region:
                raise ValueError(f"screen_region must contain '{key}'")
        
        # MSS screen capture object (reused for performance)
        self.sct = mss.mss()
        
        # Target dimensions for RL
        self.target_width = config.FRAME_WIDTH
        self.target_height = config.FRAME_HEIGHT
        
        # Store last captured frame for debugging/comparison
        self.last_frame_raw = None
        self.last_frame_processed = None
        
        print(f"[ScreenCapture] Initialized with region: {self.screen_region}")
        print(f"[ScreenCapture] Target size: {self.target_width}x{self.target_height}")
    
    def capture_raw(self) -> np.ndarray:
        """
        Capture raw screen region without preprocessing.
        
        Returns:
            np.ndarray: BGR image (H, W, 3) in uint8 format
        
        Notes:
            - MSS returns BGRA format, we convert to BGR
            - Useful for debugging and visualization
        """
        # Capture screen region using MSS
        sct_img = self.sct.grab(self.screen_region)
        
        # Convert from MSS screenshot to NumPy array (BGRA format)
        # MSS is very fast because it directly writes to NumPy array
        img = np.array(sct_img)
        
        # Convert BGRA to BGR (remove alpha channel)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        
        self.last_frame_raw = img_bgr
        return img_bgr
    
    def capture(self) -> np.ndarray:
        """
        Capture and preprocess screen for RL agent.
        
        Returns:
            np.ndarray: Grayscale image (H, W) normalized to [0, 1], float32
        
        Processing pipeline:
            1. Capture screen region
            2. Convert BGR to grayscale
            3. Resize to 84x84
            4. Normalize to [0, 1]
        
        Notes:
            - Grayscale reduces dimensionality (3 channels → 1)
            - 84x84 is standard for visual RL (from DQN/Atari papers)
            - Normalization helps neural network training stability
        """
        # Step 1: Capture raw frame
        img_bgr = self.capture_raw()
        
        # Step 2: Convert to grayscale
        # Grayscale is sufficient for most game mechanics
        # Reduces computation by 3x (one channel vs RGB)
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        # Step 3: Resize to target dimensions (84x84)
        # INTER_AREA is best for downsampling (reduces aliasing)
        img_resized = cv2.resize(
            img_gray,
            (self.target_width, self.target_height),
            interpolation=cv2.INTER_AREA
        )
        
        # Step 4: Normalize to [0, 1] range
        # Neural networks train better with normalized inputs
        # Convert to float32 for compatibility with PyTorch/TensorFlow
        img_normalized = img_resized.astype(np.float32) / 255.0
        
        self.last_frame_processed = img_normalized
        return img_normalized
    
    def capture_batch(self, n: int = 1) -> np.ndarray:
        """
        Capture multiple frames in sequence.
        
        Args:
            n: Number of frames to capture
        
        Returns:
            np.ndarray: Stacked frames (n, H, W) normalized to [0, 1]
        
        Notes:
            - Used for initializing frame stack
            - Simply captures the same frame n times (game doesn't move between calls)
        """
        frames = []
        for _ in range(n):
            frame = self.capture()
            frames.append(frame)
        
        return np.array(frames, dtype=np.float32)
    
    def get_frame_diff(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """
        Calculate normalized difference between two frames.
        
        Args:
            frame1: First frame (H, W) in [0, 1]
            frame2: Second frame (H, W) in [0, 1]
        
        Returns:
            float: Mean absolute difference (0-1 range)
        
        Notes:
            - Used for game-over detection (sudden scene changes)
            - Higher value = more different frames
            - Typical game frames differ by 0.01-0.1
            - Game-over/reset often differs by 0.3-0.8
        """
        if frame1.shape != frame2.shape:
            raise ValueError("Frames must have same shape")
        
        # Calculate absolute difference
        diff = np.abs(frame1 - frame2)
        
        # Return mean difference (normalized to 0-1)
        return float(np.mean(diff))
    
    def save_frame(self, filepath: str, frame: np.ndarray = None, processed: bool = True):
        """
        Save a frame to disk for debugging.
        
        Args:
            filepath: Path to save image (e.g., 'debug/frame.png')
            frame: Frame to save (if None, uses last captured)
            processed: If True, saves processed frame; if False, saves raw frame
        """
        if frame is None:
            frame = self.last_frame_processed if processed else self.last_frame_raw
        
        if frame is None:
            print("[ScreenCapture] No frame to save")
            return
        
        # If frame is normalized [0, 1], convert back to [0, 255]
        if frame.dtype == np.float32 and frame.max() <= 1.0:
            frame = (frame * 255).astype(np.uint8)
        
        cv2.imwrite(filepath, frame)
        print(f"[ScreenCapture] Saved frame to {filepath}")
    
    def get_region_stats(self) -> Dict:
        """
        Get statistics about captured region (for debugging).
        
        Returns:
            Dict with keys: 'mean', 'std', 'min', 'max', 'shape'
        """
        if self.last_frame_processed is None:
            return {"error": "No frame captured yet"}
        
        return {
            "mean": float(np.mean(self.last_frame_processed)),
            "std": float(np.std(self.last_frame_processed)),
            "min": float(np.min(self.last_frame_processed)),
            "max": float(np.max(self.last_frame_processed)),
            "shape": self.last_frame_processed.shape
        }
    
    def close(self):
        """
        Clean up resources.
        
        Should be called when done with screen capture.
        """
        self.sct.close()
        print("[ScreenCapture] Closed")
    
    def __del__(self):
        """Destructor - ensures MSS is closed."""
        if hasattr(self, 'sct'):
            self.sct.close()


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def test_screen_capture():
    """
    Test function to verify screen capture is working.
    
    Run this to check your screen region configuration:
        python -c "from env.screen_capture import test_screen_capture; test_screen_capture()"
    """
    print("=" * 60)
    print("Screen Capture Test")
    print("=" * 60)
    
    sc = ScreenCapture()
    
    # Capture and display stats
    print("\nCapturing frame...")
    frame = sc.capture()
    
    stats = sc.get_region_stats()
    print(f"\nFrame statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Save test frames
    import os
    os.makedirs("debug", exist_ok=True)
    
    sc.save_frame("debug/test_raw.png", processed=False)
    sc.save_frame("debug/test_processed.png", processed=True)
    
    print("\n✓ Test complete!")
    print("  - Raw frame saved to: debug/test_raw.png")
    print("  - Processed frame saved to: debug/test_processed.png")
    print("\nCheck these images to verify your screen region is correct.")
    
    sc.close()


if __name__ == "__main__":
    # Run test when script is executed directly
    test_screen_capture()


