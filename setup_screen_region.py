"""
setup_screen_region.py

Interactive tool to help configure screen region for the game.

This script helps you:
1. Identify the exact coordinates of your game window
2. Verify the screen capture is working correctly
3. Generate the correct config settings

Usage:
    python setup_screen_region.py
"""

import cv2
import numpy as np
import mss
import mss.tools


def get_full_screen():
    """Capture full screen."""
    with mss.mss() as sct:
        monitor = sct.monitors[1]  # Primary monitor
        sct_img = sct.grab(monitor)
        img = np.array(sct_img)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR), monitor


def interactive_setup():
    """Interactive screen region setup."""
    print("=" * 80)
    print("Screen Region Setup Tool")
    print("=" * 80)
    
    print("\nThis tool will help you configure the screen region for your game.")
    print("\nInstructions:")
    print("1. A window will open showing your full screen")
    print("2. Click and drag to select your game window")
    print("3. Press ENTER when satisfied, or ESC to cancel")
    print("4. The configuration will be saved to config.py")
    
    input("\nPress Enter to continue...")
    
    # Capture full screen
    print("\nCapturing screen...")
    img, monitor = get_full_screen()
    
    print(f"Screen size: {monitor['width']}x{monitor['height']}")
    print("\nOpening selection window...")
    
    # Variables for ROI selection
    roi = None
    
    # Select ROI
    window_name = "Select Game Window (Press ENTER when done, ESC to cancel)"
    roi = cv2.selectROI(window_name, img, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_name)
    
    if roi == (0, 0, 0, 0):
        print("\nSelection cancelled.")
        return
    
    x, y, w, h = roi
    
    print("\n" + "=" * 80)
    print("Selected Region:")
    print("=" * 80)
    print(f"  Top:    {y}")
    print(f"  Left:   {x}")
    print(f"  Width:  {w}")
    print(f"  Height: {h}")
    print("=" * 80)
    
    # Show preview of selected region
    print("\nShowing preview of selected region...")
    preview = img[y:y+h, x:x+w]
    
    cv2.imshow("Preview (Press any key to continue)", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Ask if user wants to save
    response = input("\nSave this configuration to config.py? (y/n): ")
    
    if response.lower() == 'y':
        # Read current config
        config_path = "config.py"
        with open(config_path, 'r') as f:
            config_content = f.read()
        
        # Replace SCREEN_REGION
        import re
        pattern = r'SCREEN_REGION = \{[^}]+\}'
        new_region = f'''SCREEN_REGION = {{
    "top": {y},      # Y position of top-left corner
    "left": {x},     # X position of top-left corner  
    "width": {w},    # Game window width
    "height": {h}    # Game window height
}}'''
        
        config_content = re.sub(pattern, new_region, config_content)
        
        # Write back
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        print(f"\n✓ Configuration saved to {config_path}")
        print("\nYou can now run:")
        print("  python -c \"from env.screen_capture import test_screen_capture; test_screen_capture()\"")
        print("to verify the screen capture is working correctly.")
    else:
        print("\nConfiguration not saved. You can manually edit config.py:")
        print(f"\nSCREEN_REGION = {{")
        print(f"    'top': {y},")
        print(f"    'left': {x},")
        print(f"    'width': {w},")
        print(f"    'height': {h}")
        print(f"}}")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    interactive_setup()
