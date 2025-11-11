import os
import json
import random
import torch
import torch.nn as nn

# --- User Configuration ---
# TODO: Replace this with your actual model architecture
class QNetwork(nn.Module):
    def __init__(self):
        super(QNetwork, self).__init__()
        self.layer1 = nn.Linear(8, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, 4)

    def forward(self, state):
        x = torch.relu(self.layer1(state))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)

# TODO: Adjust the path to your best model checkpoint
MODEL_PATH = './models/best_model.pth'
INPUT_EPISODES_DIR = './episodes'
OUTPUT_EPISODES_DIR = './episodes_vals'
NUM_EPISODES_TO_PROCESS = 10

# --- Main Script ---

def load_model(path):
    """
    Loads the PyTorch model from the given path.
    """
    model = QNetwork()
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=torch.device('cpu')))
        print(f"Successfully loaded model from {path}")
    else:
        print(f"Warning: Model file not found at {path}.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
        print(f"A new, untrained placeholder model was saved to {path}")
        
    model.eval()
    return model

def process_episodes(model):
    """
    Loads episodes, calculates state values, and saves augmented copies
    with reward, total_score, and a 'won' flag.
    """
    if not os.path.isdir(INPUT_EPISODES_DIR):
        print(f"Error: Input directory '{INPUT_EPISODES_DIR}' not found.")
        return

    os.makedirs(OUTPUT_EPISODES_DIR, exist_ok=True)
    print(f"Output will be saved to '{OUTPUT_EPISODES_DIR}'")

    try:
        all_episode_files = [f for f in os.listdir(INPUT_EPISODES_DIR) if f.endswith('.json')]
    except FileNotFoundError:
        print(f"Error: Could not list files in '{INPUT_EPISODES_DIR}'.")
        return
        
    if not all_episode_files:
        print(f"No .json files found in '{INPUT_EPISODES_DIR}'.")
        return

    num_to_process = min(NUM_EPISODES_TO_PROCESS, len(all_episode_files))
    episodes_to_process = random.sample(all_episode_files, num_to_process)
    print(f"Randomly selected {len(episodes_to_process)} episodes to process...")

    for filename in episodes_to_process:
        input_filepath = os.path.join(INPUT_EPISODES_DIR, filename)
        output_filepath = os.path.join(OUTPUT_EPISODES_DIR, filename)
        
        print(f"  Processing '{filename}'...")

        with open(input_filepath, 'r') as f:
            try:
                episode_data = json.load(f)
            except json.JSONDecodeError:
                print(f"    Warning: Could not decode JSON from '{filename}'. Skipping.")
                continue

        # --- Data Extraction Logic ---
        # TODO: Adjust this logic if your source JSON format is different.
        # Assumes source format is either:
        # 1. [ { "state": [], "reward": N, "done": bool }, ... ]
        # 2. { "total_score": N, "steps": [ { "state": [], "reward": N, "done": bool } ] }

        episode_steps = []
        total_score = None

        if isinstance(episode_data, list):
            # Case 1: JSON is a list of steps directly
            episode_steps = episode_data
            # Calculate total_score from rewards if not explicitly provided
            total_score = sum(step.get('reward', 0) for step in episode_steps)
        elif isinstance(episode_data, dict):
            # Case 2: JSON is a dict with 'steps' and 'total_score'
            episode_steps = episode_data.get('steps', [])
            total_score = episode_data.get('total_score')
            if total_score is None:
                total_score = sum(step.get('reward', 0) for step in episode_steps)
        else:
            print(f"    Warning: Unexpected top-level JSON format in '{filename}'. Skipping.")
            continue

        if not episode_steps:
            print(f"    Warning: No steps found in '{filename}'. Skipping.")
            continue
        # ---

        augmented_episode = []
        for i, step in enumerate(episode_steps):
            state_list = step.get('state')
            if state_list is None:
                continue

            # Calculate state value from the model
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state_list).unsqueeze(0)
                q_values = model(state_tensor)
                state_value = q_values.max(1)[0].item()

            new_step = {
                'state': state_list,
                'reward': step.get('reward', 0),
                'value': state_value,
                'total_score': total_score
            }

            # If this is the last step and it's 'done', determine win/loss
            is_last_step = (i == len(episode_steps) - 1)
            if is_last_step and step.get('done', False):
                # TODO: Adjust this condition if your win/loss criteria is different.
                # Assumes a "win" is a final reward > 50 (e.g., +100 for landing).
                new_step['won'] = 1 if new_step['reward'] > 50 else 0
            
            augmented_episode.append(new_step)

        with open(output_filepath, 'w') as f:
            json.dump(augmented_episode, f, indent=2)

    print("\nProcessing complete.")

if __name__ == '__main__':
    q_model = load_model(MODEL_PATH)
    process_episodes(q_model)
