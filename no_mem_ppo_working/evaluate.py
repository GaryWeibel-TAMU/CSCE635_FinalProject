import torch
import numpy as np
from tqdm import tqdm

from env import DroneGridEnv
from model import ActorCritic

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model_path="ppo_lstm.pth",
             grid_size=16,
             n_obstacles=16,
             n_episodes=500,
             render=False):

    model = ActorCritic(use_lstm=True).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    env = DroneGridEnv(grid_size, n_obstacles)

    reward_list = []
    success_list = []
    length_list = []

    for _ in tqdm(range(n_episodes), desc="Evaluating"):

        state, _ = env.reset()
        done = False
        hidden = None

        total_reward = 0
        episode_length = 0
        episode_success = 0

        while not done:

            if render:
                env.render()

            state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(device)

            with torch.no_grad():
                logits, _, hidden = model(state_tensor, hidden)

            action = torch.argmax(logits.squeeze(0)).item()

            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_reward += reward
            episode_length += 1
            episode_success = info["success"]

        reward_list.append(total_reward)
        success_list.append(episode_success)
        length_list.append(episode_length)

    print("\nEvaluation Results")
    print("-------------------")
    print(f"Success Rate: {np.mean(success_list):.3f}")
    print(f"Average Reward: {np.mean(reward_list):.3f}")
    print(f"Average Episode Length: {np.mean(length_list):.2f}")

    return reward_list, success_list, length_list


if __name__ == "__main__":
    evaluate(render=False)