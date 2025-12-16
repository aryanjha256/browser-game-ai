# Assets Directory

This directory stores template images for game-over detection.

## Files

- `game_over_template.png` - Screenshot of the game-over screen (you need to create this)

## How to create game-over template

1. Play your game until the game-over screen appears
2. Run: `python -c "from env.reward import create_game_over_template; create_game_over_template()"`
3. The script will capture the current screen and save it here

Alternatively, you can manually screenshot the game-over screen and save it as `game_over_template.png` in this directory.
