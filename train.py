import os
import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm

from env import DroneGridEnv
from model import ActorCritic
from ppo import compute_gae, ppo_update

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def train(seq_len=8, l2=False, grid_size=16, model_dir="models", data_dir="data"):
    assert seq_len in (0, 8, 16), "seq_len must be 0 (no-mem), 8, or 16"
    assert grid_size in (16, 32, 64), "grid_size must be 16, 32, or 64"
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    use_lstm = seq_len > 0
    base_tag = "nomem" if seq_len == 0 else f"ppo{seq_len}"
    tag = f"{base_tag}_gs{grid_size}"
    tag = f"{tag}_l2" if l2 else tag
    print(f"\n=== Training {tag.upper()} ===")

    if grid_size == 16:
        curriculum = [1, 4, 8, 16, 32]
    elif grid_size == 32:
        curriculum = [1, 4, 8, 16, 32, 64, 128, 256]
    else:  # grid_size == 64
        curriculum = [1, 4, 8, 16, 32, 64, 128, 256, 512]

    model = ActorCritic(input_dim=6, use_lstm=use_lstm).to(device)
    optimizer = optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4 if l2 else 0.0)

    timesteps_per_batch = 2048

    for obstacles in curriculum:
        print(f"\nTraining with {obstacles} obstacles")

        env = DroneGridEnv(grid_size, obstacles)

        reward_history = []
        success_history = []
        length_history = []

        # Rollout buffers
        rollout_states = []
        rollout_actions = []
        rollout_log_probs = []
        rollout_returns = []
        rollout_advantages = []
        rollout_init_hiddens = []

        timestep_counter = 0

        episode_bar = tqdm(range(3000), desc=f"Obstacles={obstacles}")

        for episode in episode_bar:

            state, _ = env.reset()
            done = False
            hidden = None
            init_hidden = None

            total_reward = 0
            episode_length = 0
            episode_success = 0
            terminated = False
            truncated = False

            episode_states = []
            episode_actions = []
            episode_rewards = []
            episode_log_probs = []
            episode_values = []

            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(device)

                if init_hidden is None:
                    init_hidden = (
                        (hidden[0].detach().clone(), hidden[1].detach().clone())
                        if hidden is not None else None
                    )

                with torch.no_grad():
                    logits, value, hidden = model(state_tensor, hidden)

                dist = torch.distributions.Categorical(logits=logits.squeeze())
                action = dist.sample()

                next_state, reward, terminated, truncated, info = env.step(action.item())
                done = terminated or truncated

                total_reward += reward
                episode_length += 1
                episode_success = info["success"]

                episode_states.append(state_tensor.squeeze(0).squeeze(0))
                episode_actions.append(action.squeeze())
                episode_rewards.append(reward)
                episode_log_probs.append(dist.log_prob(action).squeeze())
                episode_values.append(value.squeeze())

                state = next_state

            # Bootstrap value for truncated episodes
            if truncated and not terminated:
                last_state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(device)
                with torch.no_grad():
                    _, last_value, _ = model(last_state_tensor, hidden)
                last_val = last_value.item()
            else:
                last_val = 0.0

            # Compute GAE
            returns = compute_gae(episode_rewards, episode_values, last_value=last_val)

            returns_tensor = torch.tensor(returns, dtype=torch.float32).to(device)
            values_tensor = torch.stack(episode_values).detach()
            advantages_tensor = (returns_tensor - values_tensor).detach()

            rollout_states.append(torch.stack(episode_states))
            rollout_actions.append(torch.stack(episode_actions))
            rollout_log_probs.append(torch.stack(episode_log_probs))
            rollout_returns.append(returns_tensor)
            rollout_advantages.append(advantages_tensor)
            rollout_init_hiddens.append(init_hidden)

            timestep_counter += len(episode_rewards)

            # PPO update when batch full
            if timestep_counter >= timesteps_per_batch:

                all_advantages = torch.cat(rollout_advantages)
                adv_mean = all_advantages.mean()
                adv_std = all_advantages.std(unbiased=False) + 1e-8
                rollout_advantages = [(a - adv_mean) / adv_std for a in rollout_advantages]

                for ep_states, ep_actions, ep_log_probs, ep_returns, ep_advantages, ep_init_hidden in zip(
                    rollout_states,
                    rollout_actions,
                    rollout_log_probs,
                    rollout_returns,
                    rollout_advantages,
                    rollout_init_hiddens,
                ):
                    ppo_update(
                        model,
                        optimizer,
                        ep_states,
                        ep_actions,
                        ep_log_probs,
                        ep_returns,
                        ep_advantages,
                        init_hidden=ep_init_hidden,
                        clip_eps=0.2,
                        ppo_epochs=4,
                        seq_len=seq_len if use_lstm else None,
                    )

                rollout_states = []
                rollout_actions = []
                rollout_log_probs = []
                rollout_returns = []
                rollout_advantages = []
                rollout_init_hiddens = []
                timestep_counter = 0

            reward_history.append(total_reward)
            success_history.append(episode_success)
            length_history.append(episode_length)

            avg_reward = np.mean(reward_history[-100:])
            avg_success = np.mean(success_history[-100:])
            avg_length = np.mean(length_history[-100:])

            episode_bar.set_postfix(
                avg_reward=round(avg_reward, 3),
                success_rate=round(avg_success, 3),
                avg_length=round(avg_length, 1),
            )

        # Save metrics tagged with seq_len and obstacle count
        np.save(os.path.join(data_dir, f"rewards_obs{obstacles}_{tag}.npy"), np.array(reward_history))
        np.save(os.path.join(data_dir, f"success_obs{obstacles}_{tag}.npy"), np.array(success_history))
        np.save(os.path.join(data_dir, f"length_obs{obstacles}_{tag}.npy"),  np.array(length_history))

    model_path = os.path.join(model_dir, f"model_{tag}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"\nTraining complete. Model saved as {model_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seq_len",
        type=int,
        default=8,
        choices=[0, 8, 16],
        help="LSTM sequence length: 0 for no-mem, 8 for PPO8, 16 for PPO16",
    )
    parser.add_argument(
        "--l2",
        action="store_true",
        help="Enable L2 regularization (weight_decay=1e-4)",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=16,
        choices=[16, 32, 64],
        help="Grid size for training worlds",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models",
        help="Directory for saving trained model files",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory for saving training metric files",
    )
    args = parser.parse_args()

    train(
        seq_len=args.seq_len,
        l2=args.l2,
        grid_size=args.grid_size,
        model_dir=args.model_dir,
        data_dir=args.data_dir,
    )