"""
play.py

Run trained PPO agent on browser game (inference mode).

This script:
1. Loads a trained model
2. Creates the game environment
3. Runs the agent for multiple episodes
4. Displays performance statistics

Usage:
    python play.py --model models/ppo_browser_runner_final.zip
    python play.py --model models/ppo_browser_runner_1000000_steps.zip --episodes 10
    python play.py --model models/ppo_browser_runner_final.zip --render
"""

import os
import argparse
import time
from datetime import datetime

import numpy as np
from stable_baselines3 import PPO

from env.browser_env import BrowserRunnerEnv
import config


def play_episode(env: BrowserRunnerEnv, model: PPO, render: bool = True,
                deterministic: bool = True, delay: float = 0.0) -> dict:
    """
    Play one episode with the trained agent.
    
    Args:
        env: Game environment
        model: Trained PPO model
        render: Whether to display frames
        deterministic: If True, use deterministic actions (no exploration)
        delay: Seconds to wait between steps (for human observation)
    
    Returns:
        dict: Episode statistics (reward, length, etc.)
    """
    # Reset environment
    observation, info = env.reset()
    
    episode_reward = 0.0
    episode_length = 0
    done = False
    
    # Track action distribution
    action_counts = {i: 0 for i in range(env.action_space.n)}
    
    while not done:
        # Get action from model
        action, _states = model.predict(observation, deterministic=deterministic)
        
        # Execute action
        observation, reward, terminated, truncated, info = env.step(action)
        
        # Update statistics
        episode_reward += reward
        episode_length += 1
        action_counts[int(action)] += 1
        
        done = terminated or truncated
        
        # Optional delay for human observation
        if delay > 0:
            time.sleep(delay)
        
        # Render if enabled
        if render:
            env.render()
    
    return {
        'reward': episode_reward,
        'length': episode_length,
        'action_counts': action_counts
    }


def play(model_path: str, num_episodes: int = 5, render: bool = True,
         deterministic: bool = True, delay: float = 0.0):
    """
    Run trained agent for multiple episodes.
    
    Args:
        model_path: Path to trained model (.zip file)
        num_episodes: Number of episodes to run
        render: Whether to display frames
        deterministic: If True, use deterministic policy (no randomness)
        delay: Seconds to wait between steps
    """
    print("=" * 80)
    print("Browser Game AI - Play Mode")
    print("=" * 80)
    
    # Validate model path
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
    
    print(f"\nConfiguration:")
    print(f"  Model: {model_path}")
    print(f"  Episodes: {num_episodes}")
    print(f"  Render: {render}")
    print(f"  Deterministic: {deterministic}")
    print(f"  Delay: {delay}s")
    
    # Load model
    print("\n" + "-" * 80)
    print("Loading model...")
    print("-" * 80)
    
    try:
        model = PPO.load(model_path, device=config.DEVICE)
        print(f"✓ Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Create environment
    print("\n" + "-" * 80)
    print("Creating environment...")
    print("-" * 80)
    
    env = BrowserRunnerEnv(render_mode='human' if render else None)
    print(f"✓ Environment created")
    
    # Important: Make sure game is running!
    print("\n" + "!" * 80)
    print("IMPORTANT: Make sure your browser game is running and visible!")
    print("!" * 80)
    print("\nThe agent will start playing in 3 seconds...")
    
    for i in range(3, 0, -1):
        print(f"{i}...")
        time.sleep(1)
    
    # Play episodes
    print("\n" + "=" * 80)
    print(f"Playing {num_episodes} episodes...")
    print("=" * 80 + "\n")
    
    episode_rewards = []
    episode_lengths = []
    all_action_counts = {i: 0 for i in range(env.action_space.n)}
    
    start_time = datetime.now()
    
    for episode in range(num_episodes):
        print(f"\n[Episode {episode + 1}/{num_episodes}]")
        print("-" * 40)
        
        # Play one episode
        stats = play_episode(env, model, render=render, 
                           deterministic=deterministic, delay=delay)
        
        episode_rewards.append(stats['reward'])
        episode_lengths.append(stats['length'])
        
        # Aggregate action counts
        for action, count in stats['action_counts'].items():
            all_action_counts[action] += count
        
        # Print episode stats
        print(f"Reward: {stats['reward']:.2f}")
        print(f"Length: {stats['length']} steps")
        print(f"Actions: {stats['action_counts']}")
    
    # Calculate overall statistics
    elapsed_time = (datetime.now() - start_time).total_seconds()
    
    print("\n" + "=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    
    print(f"\nEpisodes played: {num_episodes}")
    print(f"Total time: {elapsed_time:.1f}s")
    
    print(f"\nReward:")
    print(f"  Mean: {np.mean(episode_rewards):.2f}")
    print(f"  Std:  {np.std(episode_rewards):.2f}")
    print(f"  Min:  {np.min(episode_rewards):.2f}")
    print(f"  Max:  {np.max(episode_rewards):.2f}")
    
    print(f"\nEpisode length:")
    print(f"  Mean: {np.mean(episode_lengths):.1f} steps")
    print(f"  Std:  {np.std(episode_lengths):.1f} steps")
    print(f"  Min:  {np.min(episode_lengths)} steps")
    print(f"  Max:  {np.max(episode_lengths)} steps")
    
    # Print action distribution
    total_actions = sum(all_action_counts.values())
    print(f"\nAction distribution (total: {total_actions}):")
    
    action_names = config.ACTION_KEYS
    for action, count in sorted(all_action_counts.items()):
        percentage = (count / total_actions * 100) if total_actions > 0 else 0
        key_name = action_names.get(action, 'unknown')
        if key_name is None:
            key_name = 'NOOP'
        print(f"  Action {action} ({key_name}): {count} ({percentage:.1f}%)")
    
    print("\n" + "=" * 80)
    
    # Close environment
    env.close()
    
    print("\n✓ Play session completed")
    print("=" * 80 + "\n")


def interactive_play(model_path: str):
    """
    Interactive play mode where user can control episodes manually.
    
    Args:
        model_path: Path to trained model
    """
    print("=" * 80)
    print("Browser Game AI - Interactive Mode")
    print("=" * 80)
    
    # Load model
    print("\nLoading model...")
    model = PPO.load(model_path, device=config.DEVICE)
    
    # Create environment
    env = BrowserRunnerEnv(render_mode='human')
    
    print("\n" + "!" * 80)
    print("Interactive mode: Press Enter to play each episode")
    print("Press Ctrl+C to exit")
    print("!" * 80 + "\n")
    
    episode_num = 1
    
    try:
        while True:
            input(f"\nPress Enter to play episode {episode_num} (Ctrl+C to quit)...")
            
            print(f"\n[Episode {episode_num}]")
            stats = play_episode(env, model, render=True, deterministic=True)
            
            print(f"Reward: {stats['reward']:.2f}")
            print(f"Length: {stats['length']} steps")
            
            episode_num += 1
            
    except KeyboardInterrupt:
        print("\n\nExiting interactive mode...")
    
    env.close()


def benchmark_model(model_path: str, num_episodes: int = 100):
    """
    Benchmark model performance over many episodes.
    
    Args:
        model_path: Path to trained model
        num_episodes: Number of episodes for benchmarking
    """
    print("=" * 80)
    print("Browser Game AI - Benchmark Mode")
    print("=" * 80)
    print(f"\nBenchmarking over {num_episodes} episodes...")
    print("(No rendering for maximum speed)\n")
    
    # Load model
    model = PPO.load(model_path, device=config.DEVICE)
    
    # Create environment (no rendering for speed)
    env = BrowserRunnerEnv(render_mode=None)
    
    rewards = []
    lengths = []
    
    start_time = datetime.now()
    
    for ep in range(num_episodes):
        stats = play_episode(env, model, render=False, deterministic=True)
        rewards.append(stats['reward'])
        lengths.append(stats['length'])
        
        if (ep + 1) % 10 == 0:
            print(f"Progress: {ep + 1}/{num_episodes} episodes")
    
    elapsed_time = (datetime.now() - start_time).total_seconds()
    
    # Statistics
    print("\n" + "=" * 80)
    print("Benchmark Results")
    print("=" * 80)
    
    print(f"\nEpisodes: {num_episodes}")
    print(f"Time: {elapsed_time:.1f}s ({elapsed_time/num_episodes:.2f}s per episode)")
    
    print(f"\nReward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"  Median: {np.median(rewards):.2f}")
    print(f"  Range: [{np.min(rewards):.2f}, {np.max(rewards):.2f}]")
    
    print(f"\nLength: {np.mean(lengths):.1f} ± {np.std(lengths):.1f} steps")
    print(f"  Median: {np.median(lengths):.0f} steps")
    print(f"  Range: [{np.min(lengths)}, {np.max(lengths)}] steps")
    
    print("=" * 80 + "\n")
    
    env.close()


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Run trained PPO agent on browser game",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Play 5 episodes with rendering
  python play.py --model models/ppo_browser_runner_final.zip
  
  # Play 10 episodes without rendering (faster)
  python play.py --model models/ppo_browser_runner_final.zip --episodes 10 --no-render
  
  # Interactive mode (press Enter for each episode)
  python play.py --model models/ppo_browser_runner_final.zip --interactive
  
  # Benchmark performance over 100 episodes
  python play.py --model models/ppo_browser_runner_final.zip --benchmark --episodes 100
  
  # Slow playback for observation
  python play.py --model models/ppo_browser_runner_final.zip --delay 0.1
        """
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model (.zip file)'
    )
    
    parser.add_argument(
        '--episodes',
        type=int,
        default=5,
        help='Number of episodes to play (default: 5)'
    )
    
    parser.add_argument(
        '--no-render',
        action='store_true',
        help='Disable rendering (faster, no visualization)'
    )
    
    parser.add_argument(
        '--stochastic',
        action='store_true',
        help='Use stochastic policy (exploration), default is deterministic'
    )
    
    parser.add_argument(
        '--delay',
        type=float,
        default=0.0,
        help='Delay between steps in seconds (for human observation)'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Interactive mode: press Enter to play each episode'
    )
    
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Benchmark mode: measure performance over many episodes'
    )
    
    args = parser.parse_args()
    
    # Run in appropriate mode
    if args.interactive:
        interactive_play(args.model)
    elif args.benchmark:
        benchmark_model(args.model, num_episodes=args.episodes)
    else:
        play(
            model_path=args.model,
            num_episodes=args.episodes,
            render=not args.no_render,
            deterministic=not args.stochastic,
            delay=args.delay
        )


if __name__ == "__main__":
    main()


