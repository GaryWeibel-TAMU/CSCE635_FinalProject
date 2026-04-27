import os
import torch
import numpy as np
from tqdm import tqdm

from env import DroneGridEnv
from model import ActorCritic

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _default_model_path(grid_size, model_dir="models"):
    candidates = [
        os.path.join(model_dir, f"model_ppo16_gs{grid_size}.pth"),
        os.path.join(model_dir, f"model_ppo8_gs{grid_size}.pth"),
        os.path.join(model_dir, f"model_ppo16.pth"),
        os.path.join(model_dir, "ppo_lstm.pth"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def evaluate(model_path=None,
             grid_size=16,
             n_obstacles=16,
             n_episodes=500,
             render=False,
             model_dir="models"):
    if model_path is None:
        model_path = _default_model_path(grid_size, model_dir)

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
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to a trained model checkpoint",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=16,
        choices=[16, 32, 64],
        help="Grid size of the environment to evaluate",
    )
    parser.add_argument(
        "--n-obstacles",
        type=int,
        default=16,
        help="Number of obstacles in the evaluation environment",
    )
    parser.add_argument(
        "--n-episodes",
        type=int,
        default=500,
        help="Number of evaluation episodes",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render the environment during evaluation",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models",
        help="Directory to search for model checkpoints",
    )
    args = parser.parse_args()

    evaluate(
        model_path=args.model_path,
        grid_size=args.grid_size,
        n_obstacles=args.n_obstacles,
        n_episodes=args.n_episodes,
        render=args.render,
        model_dir=args.model_dir,
    )