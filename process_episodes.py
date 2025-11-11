import os
import json
import random
import torch
import torch.nn as nn

# --- User Configuration ---
# TODO: Replace this with your actual model architecture
# This is a placeholder network. The state size is 8 for LunarLander.
# The output size is 4, corresponding to the 4 possible actions.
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
        # Load the saved state dictionary into the model
        # Use `map_location` if you're loading a GPU-trained model on a CPU
        model.load_state_dict(torch.load(path, map_location=torch.device('cpu')))
        print(f"Successfully loaded model from {path}")
    else:
        print(f"Warning: Model file not found at {path}.")
        print("A new, untrained model will be used for value calculation.")
        # Create the directory if it doesn't exist, to hint to the user
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
        print(f"Saved a new placeholder model to {path}")
        
    model.eval()  # Set the model to evaluation mode
    return model

def process_episodes(model):
    """
    Loads episodes, calculates state values, and saves augmented copies.
    """
    if not os.path.isdir(INPUT_EPISODES_DIR):
        print(f"Error: Input directory '{INPUT_EPISODES_DIR}' not found.")
        return

    # Ensure the output directory exists
    os.makedirs(OUTPUT_EPISODES_DIR, exist_ok=True)
    print(f"Output will be saved to '{OUTPUT_EPISODES_DIR}'")

    # Get all episode filenames
    try:
        all_episode_files = [f for f in os.listdir(INPUT_EPISODES_DIR) if f.endswith('.json')]
    except FileNotFoundError:
        print(f"Error: Could not list files in '{INPUT_EPISODES_DIR}'. Does it exist?")
        return
        
    if not all_episode_files:
        print(f"No .json files found in '{INPUT_EPISODES_DIR}'.")
        return

    # Select a random subset of episodes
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

        augmented_episode = []
        # The data can be a list of dicts, or a dict with a 'states' key
        steps = episode_data if isinstance(episode_data, list) else episode_data.get('states', [])

        for step in steps:
            # Handle both list-of-lists and list-of-dicts formats
            if isinstance(step, dict) and 'state' in step:
                state_list = step['state']
            elif isinstance(step, list):
                state_list = step
            else:
                continue # Skip malformed steps

            # Calculate state value
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state_list).unsqueeze(0)
                q_values = model(state_tensor)
                state_value = q_values.max(1)[0].item()

            # Create augmented data point
            new_step = step.copy() if isinstance(step, dict) else {'state': step}
            new_step['value'] = state_value
            augmented_episode.append(new_step)

        # Save the new file
        with open(output_filepath, 'w') as f:
            json.dump(augmented_episode, f, indent=2)

    print("\nProcessing complete.")

if __name__ == '__main__':
    # Load the agent's model
    q_model = load_model(MODEL_PATH)
    # Process the episodes
    process_episodes(q_model)
