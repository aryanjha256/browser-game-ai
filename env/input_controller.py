"""
input_controller.py

Keyboard input injection module using PyAutoGUI.

This module translates discrete RL actions into keyboard inputs that
the browser game can receive, simulating human-like control.

PyAutoGUI is chosen because:
- Cross-platform (Windows, Linux, macOS)
- Simple API for keyboard control
- Reliable key press simulation
- Widely used and well-maintained
"""

import pyautogui
import time
from typing import Optional, Dict
import config


class InputController:
    """
    Handles keyboard input injection for browser game control.
    
    Maps discrete RL actions to keyboard key presses with configurable
    timing to simulate human-like input.
    """
    
    def __init__(self, action_keys: Dict[int, Optional[str]] = None, 
                 key_duration: float = None):
        """
        Initialize input controller.
        
        Args:
            action_keys: Dict mapping action indices to key names
                        If None, uses config.ACTION_KEYS
            key_duration: How long to hold keys (seconds)
                         If None, uses config.KEY_PRESS_DURATION
        """
        self.action_keys = action_keys or config.ACTION_KEYS
        self.key_duration = key_duration or config.KEY_PRESS_DURATION
        
        # Validate action keys
        if 0 not in self.action_keys:
            raise ValueError("Action 0 (NOOP) must be defined in action_keys")
        
        # PyAutoGUI safety features
        # Fail-safe: move mouse to corner to abort (disabled for automation)
        pyautogui.FAILSAFE = False
        
        # Pause between PyAutoGUI calls (0 for maximum speed)
        pyautogui.PAUSE = 0.0
        
        # Track last action for debugging
        self.last_action = None
        self.action_count = {action: 0 for action in self.action_keys.keys()}
        
        print(f"[InputController] Initialized with {len(self.action_keys)} actions")
        print(f"[InputController] Key duration: {self.key_duration}s")
        self._print_action_mapping()
    
    def _print_action_mapping(self):
        """Print action → key mapping for user reference."""
        print("[InputController] Action mapping:")
        for action, key in sorted(self.action_keys.items()):
            key_name = key if key is not None else "NOOP"
            print(f"  Action {action}: {key_name}")
    
    def execute_action(self, action: int) -> bool:
        """
        Execute a discrete action by pressing the corresponding key.
        
        Args:
            action: Integer action index (0 = NOOP, 1+ = actual keys)
        
        Returns:
            bool: True if action executed successfully, False otherwise
        
        Notes:
            - Action 0 (NOOP) does nothing
            - Other actions press and release the corresponding key
            - Uses pyautogui.press() for simple key presses
        """
        # Validate action
        if action not in self.action_keys:
            print(f"[InputController] Warning: Invalid action {action}")
            return False
        
        # Get key name
        key = self.action_keys[action]
        
        # Update tracking
        self.last_action = action
        self.action_count[action] += 1
        
        # Execute action
        if key is None:
            # NOOP - do nothing
            return True
        else:
            try:
                # Press and hold key for specified duration
                # This is more realistic than instant press/release
                pyautogui.keyDown(key)
                time.sleep(self.key_duration)
                pyautogui.keyUp(key)
                return True
            except Exception as e:
                print(f"[InputController] Error executing action {action} (key={key}): {e}")
                return False
    
    def execute_key(self, key: str, duration: float = None) -> bool:
        """
        Execute a specific key press (useful for custom controls).
        
        Args:
            key: Key name (e.g., 'space', 'up', 'a')
            duration: How long to hold key (if None, uses default)
        
        Returns:
            bool: True if successful
        """
        duration = duration or self.key_duration
        
        try:
            pyautogui.keyDown(key)
            time.sleep(duration)
            pyautogui.keyUp(key)
            return True
        except Exception as e:
            print(f"[InputController] Error pressing key {key}: {e}")
            return False
    
    def reset(self):
        """
        Reset controller state (release all keys).
        
        This is important to call between episodes to ensure no keys
        are stuck in pressed state.
        """
        # Release all keys that might be pressed
        for key in self.action_keys.values():
            if key is not None:
                try:
                    pyautogui.keyUp(key)
                except:
                    pass  # Ignore errors from keys that aren't pressed
        
        # Reset tracking
        self.last_action = None
    
    def get_action_stats(self) -> Dict:
        """
        Get statistics about action execution (for debugging/analysis).
        
        Returns:
            Dict with action counts and last action
        """
        total_actions = sum(self.action_count.values())
        
        stats = {
            "total_actions": total_actions,
            "last_action": self.last_action,
            "action_distribution": {}
        }
        
        # Calculate action distribution percentages
        if total_actions > 0:
            for action, count in self.action_count.items():
                percentage = (count / total_actions) * 100
                key_name = self.action_keys[action] or "NOOP"
                stats["action_distribution"][f"{action}_{key_name}"] = {
                    "count": count,
                    "percentage": round(percentage, 2)
                }
        
        return stats
    
    def print_stats(self):
        """Print action execution statistics."""
        stats = self.get_action_stats()
        
        print("\n" + "=" * 60)
        print("Input Controller Statistics")
        print("=" * 60)
        print(f"Total actions executed: {stats['total_actions']}")
        print(f"Last action: {stats['last_action']}")
        print("\nAction distribution:")
        
        for action_name, data in sorted(stats['action_distribution'].items()):
            print(f"  {action_name}: {data['count']} ({data['percentage']}%)")
        print("=" * 60 + "\n")
    
    def test_all_actions(self, delay: float = 1.0):
        """
        Test all actions in sequence (useful for debugging).
        
        Args:
            delay: Seconds to wait between actions
        
        Warning:
            This will actually press keys! Make sure game window is focused.
        """
        print("[InputController] Testing all actions...")
        print("Make sure the game window is focused!")
        time.sleep(3)  # Give user time to focus window
        
        for action in sorted(self.action_keys.keys()):
            key = self.action_keys[action]
            key_name = key if key is not None else "NOOP"
            
            print(f"Executing action {action} ({key_name})...")
            self.execute_action(action)
            time.sleep(delay)
        
        print("✓ Test complete!")


# ============================================================================
# ADVANCED INPUT METHODS (for swipe/touch games)
# ============================================================================

class SwipeController(InputController):
    """
    Extended controller for swipe-based games (mobile-style controls).
    
    If your game uses swipe gestures instead of keyboard, use this class.
    It simulates swipes by moving the mouse and dragging.
    """
    
    def __init__(self, swipe_start: tuple = None, swipe_distance: int = 200,
                 swipe_duration: float = 0.2, **kwargs):
        """
        Initialize swipe controller.
        
        Args:
            swipe_start: (x, y) starting position for swipes
                        If None, uses center of screen region
            swipe_distance: Pixels to swipe in each direction
            swipe_duration: Time to complete swipe (seconds)
            **kwargs: Passed to InputController
        """
        super().__init__(**kwargs)
        
        # Calculate swipe start position (center of game region)
        if swipe_start is None:
            screen_region = config.SCREEN_REGION
            self.swipe_start = (
                screen_region['left'] + screen_region['width'] // 2,
                screen_region['top'] + screen_region['height'] // 2
            )
        else:
            self.swipe_start = swipe_start
        
        self.swipe_distance = swipe_distance
        self.swipe_duration = swipe_duration
        
        print(f"[SwipeController] Swipe start: {self.swipe_start}")
        print(f"[SwipeController] Swipe distance: {swipe_distance}px")
    
    def execute_action(self, action: int) -> bool:
        """
        Execute swipe action.
        
        Action mapping:
            0: NOOP
            1: Swipe up
            2: Swipe down
            3: Swipe left
            4: Swipe right
        """
        if action not in self.action_keys:
            return False
        
        self.last_action = action
        self.action_count[action] += 1
        
        if action == 0:
            # NOOP
            return True
        
        # Calculate swipe direction
        x_start, y_start = self.swipe_start
        
        swipe_vectors = {
            1: (0, -self.swipe_distance),   # Up
            2: (0, self.swipe_distance),    # Down
            3: (-self.swipe_distance, 0),   # Left
            4: (self.swipe_distance, 0)     # Right
        }
        
        if action not in swipe_vectors:
            return False
        
        dx, dy = swipe_vectors[action]
        x_end = x_start + dx
        y_end = y_start + dy
        
        try:
            # Move to start position
            pyautogui.moveTo(x_start, y_start, duration=0)
            
            # Perform swipe (drag from start to end)
            pyautogui.drag(dx, dy, duration=self.swipe_duration, button='left')
            
            return True
        except Exception as e:
            print(f"[SwipeController] Error executing swipe {action}: {e}")
            return False


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def test_input_controller():
    """
    Test input controller functionality.
    
    Run this to verify keyboard control is working:
        python -c "from env.input_controller import test_input_controller; test_input_controller()"
    """
    print("=" * 60)
    print("Input Controller Test")
    print("=" * 60)
    
    controller = InputController()
    
    print("\nAction mapping loaded:")
    controller._print_action_mapping()
    
    print("\n" + "!" * 60)
    print("WARNING: This will press keys in 3 seconds!")
    print("Focus the game window or Notepad to see key presses.")
    print("!" * 60)
    
    response = input("\nContinue? (y/n): ")
    if response.lower() != 'y':
        print("Test cancelled.")
        return
    
    # Test all actions
    controller.test_all_actions(delay=0.5)
    
    # Print statistics
    controller.print_stats()
    
    print("\n✓ Test complete!")


if __name__ == "__main__":
    # Run test when script is executed directly
    test_input_controller()


