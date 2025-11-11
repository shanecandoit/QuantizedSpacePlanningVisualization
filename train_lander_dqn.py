"""Train a DQN agent on LunarLander-v2.

Usage: adjust parameters in main() or via constants.
"""
import argparse
import collections
from datetime import datetime
import json
import random
import time
import os
from pathlib import Path

import numpy as np

# Ensure compatibility if running against older Gym builds with NumPy 2.x
# Some gym versions reference `np.bool8` which was removed in NumPy 2.0
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_

# Prefer gymnasium (maintained); fall back to gym if gymnasium isn't available.
try:
    import gymnasium as gym
    _USE_GYMNASIUM = True
except Exception:
    import gym
    _USE_GYMNASIUM = False
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
# Use non-interactive backend to prevent GUI backend import errors on headless systems
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def to_builtin(obj):
    """Recursively convert numpy / torch types to Python built-ins for JSON serialization."""
    # NumPy array -> list
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # NumPy scalar -> python scalar
    if isinstance(obj, (np.generic,)):
        try:
            return obj.item()
        except Exception:
            return obj
    # Torch tensor -> list or scalar
    try:
        if torch.is_tensor(obj):
            if obj.numel() == 1:
                return obj.item()
            return obj.detach().cpu().tolist()
    except Exception:
        pass
    # dict/list/tuple -> recurse
    if isinstance(obj, dict):
        return {k: to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    # fallback
    return obj


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = map(np.array, zip(*batch))
        return (
            torch.tensor(states, dtype=torch.float32),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(next_states, dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def compute_td_loss(policy_net, target_net, batch, gamma, device):
    states, actions, rewards, next_states, dones = batch
    states = states.to(device)
    actions = actions.to(device)
    rewards = rewards.to(device)
    next_states = next_states.to(device)
    dones = dones.to(device)

    q_values = policy_net(states)
    q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_values = target_net(next_states)
        next_q_value = next_q_values.max(1)[0]
        expected_q_value = rewards + gamma * next_q_value * (1 - dones)

    loss = nn.functional.mse_loss(q_value, expected_q_value)

    return loss


def train(env_name='LunarLander-v2',
          episodes=1500,
          batch_size=64,
          gamma=0.99,
          replay_capacity=100_000,
          lr=1e-3,
          sync_every=1000,
          start_training=1000,
          epsilon_start=1.0,
          epsilon_final=0.01,
          epsilon_decay=50000,
          save_path='dqn_lander.pt',
          device=None,
          log_interval=10):

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(device)

    env = gym.make(env_name)
    obs_size = env.observation_space.shape[0]
    n_actions = env.action_space.n

    policy_net = DQN(obs_size, n_actions).to(device)
    target_net = DQN(obs_size, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    replay = ReplayBuffer(replay_capacity)

    total_steps = 0
    scores = []
    best_avg = -float('inf')
    start_time = time.time()

    for ep in range(1, episodes + 1):
        reset_result = env.reset()
        # gymnasium.reset() returns (obs, info). gym.reset() returns obs.
        state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        done = False
        ep_reward = 0.0

        episode_data = []

        while not done:
            total_steps += 1
            epsilon = epsilon_final + (epsilon_start - epsilon_final) * \
                np.exp(-1.0 * total_steps / epsilon_decay)

            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    s_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                    q_vals = policy_net(s_t)
                    action = int(torch.argmax(q_vals, dim=1).item())

            step_result = env.step(action)
            # gymnasium.step() returns (obs, reward, terminated, truncated, info)
            if isinstance(step_result, tuple) and len(step_result) == 5:
                next_state, reward, terminated, truncated, _info = step_result
                done = bool(terminated or truncated)
            else:
                # gym.step() old API: (obs, reward, done, info)
                next_state, reward, done, _info = step_result

            replay.push(state, action, reward, next_state, float(done))
            ep_reward += reward
            episode_data.append({'state': state, 'action': action, 'reward': reward, 
                                 'next_state': next_state, 'done': float(done), 'score': ep_reward})
            state = next_state

            # training step
            if len(replay) >= start_training and total_steps % 4 == 0:
                batch = replay.sample(batch_size)
                loss = compute_td_loss(policy_net, target_net, batch, gamma, device)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if total_steps % sync_every == 0:
                target_net.load_state_dict(policy_net.state_dict())

        scores.append(ep_reward)
        # store episode data
        if episode_data:
            score = episode_data[-1]['score']
            date_time_nano = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            # Convert episode_data to plain Python types (handles numpy, torch, etc.)
            serializable_episode = to_builtin(episode_data)
            os.makedirs("episodes", exist_ok=True)
            with open(f"episodes/episode_data_{date_time_nano}_{score}.json", "w") as f:
                json.dump(serializable_episode, f)
        episode_data = []

        # logging
        if ep % log_interval == 0:
            avg_score = np.mean(scores[-100:])
            elapsed = time.time() - start_time
            print(f"Episode {ep:4d} | Step {total_steps:7d} | EpReward {ep_reward:7.2f} | Avg100 {avg_score:7.2f} | Eps {epsilon:4.3f} | Time {elapsed:6.1f}s")

            # save best
            if avg_score > best_avg:
                best_avg = avg_score
                torch.save(policy_net.state_dict(), save_path)

        # every 100 episodes, save model
        if ep % 100 == 0:
            # avg100_score = np.mean(scores[-100:])
            avg10_score = np.mean(scores[-10:])
            os.makedirs("models", exist_ok=True)
            model_name = f"models/dqn_lander_ep{ep}_avg10_{avg10_score:.2f}.pt"
            torch.save(policy_net.state_dict(), model_name)
            print(f"Model saved to {model_name}")

    env.close()
    print(f"Training finished. Best avg100: {best_avg:.2f}. Model saved to {save_path}")
    # Save metrics and plot
    os.makedirs("plots", exist_ok=True)
    metrics_path = Path("dqn_metrics.txt")
    # Compute basic metrics
    scores_arr = np.array(scores)
    metrics = {
        'episodes': len(scores_arr),
        'best_avg100': float(best_avg),
        'mean_reward': float(np.mean(scores_arr)) if scores_arr.size else float('nan'),
        'std_reward': float(np.std(scores_arr)) if scores_arr.size else float('nan'),
        'min_reward': float(np.min(scores_arr)) if scores_arr.size else float('nan'),
        'max_reward': float(np.max(scores_arr)) if scores_arr.size else float('nan'),
    }
    with open(metrics_path, 'w') as mf:
        mf.write(f"DQN training metrics - {datetime.now().isoformat()}\n")
        for k, v in metrics.items():
            mf.write(f"{k}: {v}\n")
        mf.write("\nPer-episode rewards:\n")
        for i, s in enumerate(scores, 1):
            mf.write(f"{i}\t{s}\n")

    # Plot learning curve (episode reward)
    try:
        plt.figure(figsize=(8, 4))
        plt.plot(scores, label='episode_reward')
        if len(scores) >= 10:
            # running average over 10 episodes
            running = np.convolve(scores, np.ones(10)/10, mode='valid')
            plt.plot(range(9, 9+len(running)), running, label='avg10')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title('DQN Learning Curve')
        plt.legend()
        plt.grid(True)
        plot_file = Path('plots') / 'dqn_learning_curve.png'
        plt.tight_layout()
        plt.savefig(plot_file)
        plt.close()
        print(f"Saved metrics to {metrics_path} and plot to {plot_file}")
    except Exception as e:
        print(f"Failed to save plot: {e}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=1500)
    p.add_argument('--save', type=str, default='dqn_lander.pt')
    p.add_argument('--smoke', action='store_true', help='Run very small number of episodes for smoke test')
    return p.parse_args()


def main():
    args = parse_args()
    episodes = 5 if args.smoke else args.episodes
    train(episodes=episodes, save_path=args.save)


if __name__ == '__main__':
    main()
