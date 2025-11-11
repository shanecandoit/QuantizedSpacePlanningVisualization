#!/usr/bin/env python3
"""Utility entrypoint to train the LunarLander DQN and then process saved episodes.

This script imports the train function from `train_lander_dqn.py` and the
processing functionality from `process_episodes.py` so both run in the same
python process and share the filesystem (models/ and episodes/).

Usage examples:
  python main.py                # runs full training then processing (default counts)
  python main.py --smoke        # run a tiny smoke training (5 episodes) then process
  python main.py --skip-train   # skip training and only run processing
  python main.py --episodes 200 --process-count 20
"""
import argparse
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description='Run train_lander_dqn then process_episodes')
    p.add_argument('--skip-train', action='store_true', help='Skip the training step and only run processing')
    p.add_argument('--smoke', action='store_true', help='Run a very short smoke training (delegates to train script)')
    p.add_argument('--episodes', type=int, default=None, help='Number of training episodes to pass to train (overrides default)')
    p.add_argument('--save', type=str, default=None, help='Path to save the trained model (delegates to train)')
    p.add_argument('--process-count', type=int, default=None, help='How many episodes to process (delegates to process_episodes)')
    return p.parse_args()


def main():
    args = parse_args()

    # Import here so running `python -m main` or importing this module doesn't
    # immediately import heavy dependencies unless main() is executed.
    if not args.skip_train:
        try:
            from train_lander_dqn import train
        except Exception as e:
            print(f"Failed to import train_lander_dqn.train: {e}")
            sys.exit(2)

        train_kwargs = {}
        if args.smoke:
            train_kwargs['episodes'] = 5
        elif args.episodes is not None:
            train_kwargs['episodes'] = args.episodes
        if args.save is not None:
            train_kwargs['save_path'] = args.save

        print(f"Starting training with args: {train_kwargs}")
        # Call train; it will create episodes/ and models/ as side-effects
        train(**train_kwargs)
    else:
        print("Skipping training step as requested (--skip-train)")

    # Now run episode processing
    try:
        import process_episodes as pe
    except Exception as e:
        print(f"Failed to import process_episodes: {e}")
        sys.exit(3)

    # If user specified a process count, override the module-level constant
    if args.process_count is not None:
        # try to set the constant if present
        if hasattr(pe, 'NUM_EPISODES_TO_PROCESS'):
            print(f"Setting NUM_EPISODES_TO_PROCESS = {args.process_count}")
            setattr(pe, 'NUM_EPISODES_TO_PROCESS', args.process_count)
        else:
            print("process_episodes does not expose NUM_EPISODES_TO_PROCESS; continuing")

    # Load model and process episodes
    model = None
    if hasattr(pe, 'load_model'):
        try:
            model = pe.load_model(getattr(pe, 'MODEL_PATH', './models/best_model.pth'))
        except Exception as e:
            print(f"Error while loading model in process_episodes: {e}")
            sys.exit(4)
    else:
        print("process_episodes module doesn't provide load_model(); it must be updated to run programmatically.")
        sys.exit(5)

    if hasattr(pe, 'process_episodes'):
        try:
            pe.process_episodes(model)
        except Exception as e:
            print(f"Error while processing episodes: {e}")
            sys.exit(6)
    else:
        print("process_episodes module doesn't provide process_episodes(); cannot continue.")
        sys.exit(7)


if __name__ == '__main__':
    main()
