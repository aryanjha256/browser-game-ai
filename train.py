"""
train.py

PPO training script using Stable-Baselines3.

This script:
1. Creates the BrowserRunnerEnv
2. Initializes PPO agent with CNN policy
3. Sets up callbacks for logging and model saving
4. Runs the training loop
5. Saves the trained model

Usage:
    python train.py                    # Train from scratch
    python train.py --resume MODEL     # Resume from checkpoint
    python train.py --timesteps 5000000 # Custom training duration
"""

import os
import argparse
from datetime import datetime

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.logger import configure

from env.browser_env import BrowserRunnerEnv
import config


def make_env():
    """
    Create and wrap the environment.
    
    Returns:
        Wrapped environment ready for training
    """
    # Create base environment
    env = BrowserRunnerEnv(render_mode=None)  # No rendering during training for speed
    
    # Wrap with Monitor for episode statistics
    # Monitor logs episode rewards and lengths to a file
    env = Monitor(env, filename=os.path.join(config.LOG_DIR, "monitor.csv"))
    
    return env


def create_callbacks(log_dir: str, model_dir: str) -> CallbackList:
    """
    Create training callbacks for logging and checkpointing.
    
    Args:
        log_dir: Directory for TensorBoard logs
        model_dir: Directory for model checkpoints
    
    Returns:
        CallbackList with all callbacks
    """
    callbacks = []
    
    # Checkpoint callback: saves model periodically
    checkpoint_callback = CheckpointCallback(
        save_freq=config.SAVE_FREQ,
        save_path=model_dir,
        name_prefix=config.MODEL_NAME,
        save_replay_buffer=False,  # Don't save replay buffer (PPO doesn't use one)
        save_vecnormalize=False,
        verbose=1
    )
    callbacks.append(checkpoint_callback)
    
    # Evaluation callback: periodically evaluates the agent
    # This is optional but useful for monitoring training progress
    # Disabled by default because it requires a separate eval environment
    # eval_env = make_env()
    # eval_callback = EvalCallback(
    #     eval_env,
    #     best_model_save_path=model_dir,
    #     log_path=log_dir,
    #     eval_freq=10000,
    #     n_eval_episodes=5,
    #     deterministic=True,
    #     render=False
    # )
    # callbacks.append(eval_callback)
    
    return CallbackList(callbacks)


class ProgressCallback:
    """
    Custom callback to print training progress.
    
    Prints statistics every N timesteps to monitor training.
    """
    
    def __init__(self, print_freq: int = 10000):
        self.print_freq = print_freq
        self.n_calls = 0
        self.start_time = datetime.now()
    
    def __call__(self, locals_dict, globals_dict):
        """Called at each training step."""
        self.n_calls += 1
        
        # Print progress every print_freq steps
        if self.n_calls % self.print_freq == 0:
            elapsed = (datetime.now() - self.start_time).total_seconds()
            steps_per_sec = self.n_calls / elapsed
            
            print(f"\n[Training Progress] {self.n_calls} steps")
            print(f"  Time elapsed: {elapsed:.1f}s")
            print(f"  Speed: {steps_per_sec:.1f} steps/sec")
            
            # Try to get episode reward info
            if 'infos' in locals_dict:
                infos = locals_dict['infos']
                for info in infos:
                    if 'episode' in info:
                        ep_reward = info['episode']['r']
                        ep_length = info['episode']['l']
                        print(f"  Episode: reward={ep_reward:.1f}, length={ep_length}")
        
        return True  # Continue training


def train(resume_from: str = None, total_timesteps: int = None):
    """
    Train PPO agent on browser game.
    
    Args:
        resume_from: Path to model checkpoint to resume from
        total_timesteps: Total training timesteps (overrides config)
    """
    print("=" * 80)
    print("Browser Game AI - PPO Training")
    print("=" * 80)
    
    # Use config defaults if not specified
    total_timesteps = total_timesteps or config.TOTAL_TIMESTEPS
    
    print(f"\nConfiguration:")
    print(f"  Total timesteps: {total_timesteps:,}")
    print(f"  Learning rate: {config.LEARNING_RATE}")
    print(f"  N steps: {config.N_STEPS}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Device: {config.DEVICE}")
    print(f"  Model dir: {config.MODEL_DIR}")
    print(f"  Log dir: {config.LOG_DIR}")
    
    # Create directories
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    # Create environment
    print("\n" + "-" * 80)
    print("Creating environment...")
    print("-" * 80)
    
    env = make_env()
    
    # Note: BrowserRunnerEnv already handles frame stacking internally,
    # so we don't need VecFrameStack wrapper
    
    # Create or load model
    print("\n" + "-" * 80)
    if resume_from:
        print(f"Loading model from {resume_from}...")
        model = PPO.load(
            resume_from,
            env=env,
            device=config.DEVICE,
            verbose=config.VERBOSE
        )
        print(f"✓ Model loaded successfully")
    else:
        print("Creating new PPO model...")
        model = PPO(
            policy="CnnPolicy",  # CNN policy for image observations
            env=env,
            learning_rate=config.LEARNING_RATE,
            n_steps=config.N_STEPS,
            batch_size=config.BATCH_SIZE,
            n_epochs=config.N_EPOCHS,
            gamma=config.GAMMA,
            gae_lambda=config.GAE_LAMBDA,
            clip_range=config.CLIP_RANGE,
            ent_coef=config.ENT_COEF,
            vf_coef=config.VF_COEF,
            max_grad_norm=config.MAX_GRAD_NORM,
            policy_kwargs=config.POLICY_KWARGS,
            verbose=config.VERBOSE,
            device=config.DEVICE,
            seed=config.RANDOM_SEED,
            tensorboard_log=config.LOG_DIR
        )
        print(f"✓ Model created successfully")
    
    print("-" * 80)
    
    # Print model architecture
    print("\n" + "-" * 80)
    print("Model architecture:")
    print("-" * 80)
    print(model.policy)
    print("-" * 80)
    
    # Setup callbacks
    callbacks = create_callbacks(config.LOG_DIR, config.MODEL_DIR)
    
    # Setup custom logger
    new_logger = configure(config.LOG_DIR, ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)
    
    # Important: Make sure game is running!
    print("\n" + "!" * 80)
    print("IMPORTANT: Make sure your browser game is running and visible!")
    print("!" * 80)
    print("\nThe agent will start interacting with the game in 5 seconds...")
    print("Focus the browser window and make sure the game is ready.")
    
    import time
    for i in range(5, 0, -1):
        print(f"{i}...")
        time.sleep(1)
    
    # Start training
    print("\n" + "=" * 80)
    print("Starting training...")
    print("=" * 80)
    print(f"Training will run for {total_timesteps:,} timesteps")
    print("Press Ctrl+C to stop training early (model will be saved)")
    print("=" * 80 + "\n")
    
    start_time = datetime.now()
    
    try:
        # Train the model
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,  # Show progress bar
            reset_num_timesteps=resume_from is None  # Reset timesteps if training from scratch
        )
        
        print("\n" + "=" * 80)
        print("Training completed successfully!")
        print("=" * 80)
        
    except KeyboardInterrupt:
        print("\n" + "=" * 80)
        print("Training interrupted by user")
        print("=" * 80)
    
    finally:
        # Calculate training time
        training_time = (datetime.now() - start_time).total_seconds()
        hours = int(training_time // 3600)
        minutes = int((training_time % 3600) // 60)
        seconds = int(training_time % 60)
        
        print(f"\nTraining time: {hours}h {minutes}m {seconds}s")
        
        # Save final model
        final_model_path = os.path.join(config.MODEL_DIR, f"{config.MODEL_NAME}_final.zip")
        model.save(final_model_path)
        print(f"✓ Final model saved to: {final_model_path}")
        
        # Close environment
        env.close()
        
        print("\n" + "=" * 80)
        print("Training session ended")
        print("=" * 80)
        print("\nTo view training logs:")
        print(f"  tensorboard --logdir {config.LOG_DIR}")
        print("\nTo run the trained model:")
        print(f"  python play.py --model {final_model_path}")
        print("=" * 80 + "\n")


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Train PPO agent on browser game",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train from scratch (1M timesteps)
  python train.py
  
  # Train for 5M timesteps
  python train.py --timesteps 5000000
  
  # Resume from checkpoint
  python train.py --resume models/ppo_browser_runner_500000_steps.zip
  
  # Resume and train for more steps
  python train.py --resume models/ppo_browser_runner_final.zip --timesteps 2000000
        """
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to model checkpoint to resume training from'
    )
    
    parser.add_argument(
        '--timesteps',
        type=int,
        default=None,
        help=f'Total training timesteps (default: {config.TOTAL_TIMESTEPS:,})'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        choices=['auto', 'cpu', 'cuda', 'cuda:0', 'cuda:1'],
        help=f'Device to use for training (default: {config.DEVICE})'
    )
    
    args = parser.parse_args()
    
    # Override config if device specified
    if args.device:
        config.DEVICE = args.device
    
    # Run training
    train(resume_from=args.resume, total_timesteps=args.timesteps)


if __name__ == "__main__":
    main()


