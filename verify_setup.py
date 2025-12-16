#!/usr/bin/env python3
"""
verify_setup.py

Verification script to check that all components are working correctly.

This script tests:
1. All dependencies are installed
2. Screen capture is working
3. Input controller is functional
4. Environment can be created
5. Configuration is valid

Run this before training to ensure everything is set up correctly.

Usage:
    python verify_setup.py
"""

import sys
import os


def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def print_success(text):
    """Print success message."""
    print(f"✓ {text}")


def print_error(text):
    """Print error message."""
    print(f"✗ {text}")


def check_python_version():
    """Check Python version."""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print_error("Python 3.8 or higher is required")
        return False
    
    print_success("Python version is compatible")
    return True


def check_dependencies():
    """Check that all required packages are installed."""
    print_header("Checking Dependencies")
    
    required_packages = [
        ('numpy', 'NumPy'),
        ('cv2', 'OpenCV (opencv-python)'),
        ('mss', 'MSS'),
        ('pyautogui', 'PyAutoGUI'),
        ('gymnasium', 'Gymnasium'),
        ('stable_baselines3', 'Stable-Baselines3'),
        ('torch', 'PyTorch'),
    ]
    
    all_installed = True
    
    for module_name, display_name in required_packages:
        try:
            __import__(module_name)
            print_success(f"{display_name} installed")
        except ImportError:
            print_error(f"{display_name} NOT installed")
            all_installed = False
    
    if not all_installed:
        print("\nTo install missing packages:")
        print("  pip install -r requirements.txt")
        return False
    
    return True


def check_config():
    """Check configuration is valid."""
    print_header("Checking Configuration")
    
    try:
        import config
        print_success("config.py loaded successfully")
        
        # Check screen region
        region = config.SCREEN_REGION
        if region['width'] <= 0 or region['height'] <= 0:
            print_error("Screen region has invalid dimensions")
            print(f"  Current: {region}")
            print("\nRun: python setup_screen_region.py")
            return False
        
        print_success(f"Screen region configured: {region['width']}x{region['height']} at ({region['left']}, {region['top']})")
        
        # Check action keys
        if len(config.ACTION_KEYS) != config.NUM_ACTIONS:
            print_error("ACTION_KEYS length doesn't match NUM_ACTIONS")
            return False
        
        print_success(f"Action space configured: {config.NUM_ACTIONS} actions")
        
        return True
        
    except Exception as e:
        print_error(f"Error loading config: {e}")
        return False


def check_screen_capture():
    """Test screen capture."""
    print_header("Testing Screen Capture")
    
    try:
        from env.screen_capture import ScreenCapture
        
        sc = ScreenCapture()
        print_success("ScreenCapture initialized")
        
        # Capture a frame
        frame = sc.capture()
        print_success(f"Captured frame: shape={frame.shape}, dtype={frame.dtype}")
        
        # Check frame is valid
        if frame.shape != (84, 84):
            print_error(f"Frame has wrong shape: {frame.shape} (expected (84, 84))")
            return False
        
        if frame.dtype != 'float32':
            print_error(f"Frame has wrong dtype: {frame.dtype} (expected float32)")
            return False
        
        if frame.min() < 0 or frame.max() > 1:
            print_error(f"Frame values out of range: [{frame.min()}, {frame.max()}] (expected [0, 1])")
            return False
        
        print_success("Frame is valid")
        
        # Save test frame
        os.makedirs("debug", exist_ok=True)
        sc.save_frame("debug/verify_test.png")
        print_success("Test frame saved to debug/verify_test.png")
        
        sc.close()
        return True
        
    except Exception as e:
        print_error(f"Screen capture test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_input_controller():
    """Test input controller."""
    print_header("Testing Input Controller")
    
    try:
        from env.input_controller import InputController
        
        controller = InputController()
        print_success("InputController initialized")
        
        print_success(f"Configured {len(controller.action_keys)} actions")
        
        # Don't actually press keys in verification
        print("ℹ  Skipping actual key presses (use test_input_controller.py to test)")
        
        return True
        
    except Exception as e:
        print_error(f"Input controller test failed: {e}")
        return False


def check_environment():
    """Test environment creation."""
    print_header("Testing Environment")
    
    try:
        from env.browser_env import BrowserRunnerEnv
        
        env = BrowserRunnerEnv(render_mode=None)
        print_success("BrowserRunnerEnv created")
        
        # Check spaces
        print_success(f"Observation space: {env.observation_space.shape}")
        print_success(f"Action space: {env.action_space.n} discrete actions")
        
        # Test reset
        obs, info = env.reset()
        print_success(f"Environment reset successful: obs.shape={obs.shape}")
        
        # Check observation is valid
        if obs.shape != env.observation_space.shape:
            print_error(f"Observation shape mismatch: {obs.shape} vs {env.observation_space.shape}")
            env.close()
            return False
        
        print_success("Observation shape is correct")
        
        env.close()
        return True
        
    except Exception as e:
        print_error(f"Environment test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_model_dirs():
    """Check that model directories exist."""
    print_header("Checking Directories")
    
    import config
    
    dirs = [
        ('models', config.MODEL_DIR),
        ('logs', config.LOG_DIR),
    ]
    
    for name, path in dirs:
        if os.path.exists(path):
            print_success(f"{name} directory exists: {path}")
        else:
            print(f"ℹ  {name} directory doesn't exist yet (will be created during training): {path}")
    
    return True


def main():
    """Run all verification checks."""
    print_header("Browser Game AI - Setup Verification")
    print("This script will verify that everything is set up correctly.\n")
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Configuration", check_config),
        ("Screen Capture", check_screen_capture),
        ("Input Controller", check_input_controller),
        ("Environment", check_environment),
        ("Directories", check_model_dirs),
    ]
    
    results = []
    
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print_error(f"Unexpected error in {name}: {e}")
            results.append((name, False))
    
    # Summary
    print_header("Verification Summary")
    
    all_passed = True
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8} {name}")
        if not result:
            all_passed = False
    
    print("\n" + "=" * 80)
    
    if all_passed:
        print("\n🎉 All checks passed! You're ready to train.")
        print("\nNext steps:")
        print("  1. Open your browser game")
        print("  2. Run: python train.py")
        print("  3. Monitor training: tensorboard --logdir logs")
    else:
        print("\n⚠️  Some checks failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("  - Install dependencies: pip install -r requirements.txt")
        print("  - Configure screen region: python setup_screen_region.py")
        print("  - Check that your game is running in the browser")
    
    print("\n" + "=" * 80 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
