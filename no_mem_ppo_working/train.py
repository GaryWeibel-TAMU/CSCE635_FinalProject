import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm

from env import DroneGridEnv
from model import ActorCritic
from ppo import compute_gae, ppo_update

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train():
    curriculum = [1, 4, 8, 16, 32]
    #curriculum = [1]
    grid_size = 16

    model = ActorCritic(use_lstm=False).to(device)
    optimizer = optim.Adam(model.parameters(), lr=3e-4)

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

        timestep_counter = 0

        episode_bar = tqdm(range(3000), desc=f"Obstacles={obstacles}")

        for episode in episode_bar:

            state, _ = env.reset()
            done = False
            hidden = None

            total_reward = 0
            episode_length = 0
            episode_success = 0

            episode_states = []
            episode_actions = []
            episode_rewards = []
            episode_log_probs = []
            episode_values = []

            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(device)

                logits, value, hidden = model(state_tensor, hidden)

                dist = torch.distributions.Categorical(
                    logits=logits.squeeze(0)
                )
                action = dist.sample()

                next_state, reward, terminated, truncated, info = env.step(
                    action.item()
                )
                done = terminated or truncated

                total_reward += reward
                episode_length += 1
                episode_success = info["success"]

                episode_states.append(state_tensor.squeeze(0).squeeze(0))
                episode_actions.append(action)
                episode_rewards.append(reward)
                episode_log_probs.append(dist.log_prob(action))
                episode_values.append(value.view(-1))

                state = next_state

            # === Compute GAE ===
            returns = compute_gae(episode_rewards, episode_values)

            values_tensor = torch.cat(episode_values)
            returns_tensor = torch.tensor(
                returns, dtype=torch.float32
            ).to(device)

            advantages = returns_tensor - values_tensor

            if advantages.numel() > 1:
                advantages = (
                    (advantages - advantages.mean())
                    / (advantages.std(unbiased=False) + 1e-8)
                )

            # === Add to rollout buffer ===
            rollout_states.append(torch.stack(episode_states))
            rollout_actions.append(torch.stack(episode_actions))
            rollout_log_probs.append(
                torch.stack(episode_log_probs).detach()
            )
            rollout_returns.append(returns_tensor)
            rollout_advantages.append(advantages.detach())

            timestep_counter += len(episode_rewards)

            # === PPO Update when batch full ===
            if timestep_counter >= timesteps_per_batch:

                for ep_states, ep_actions, ep_log_probs, ep_returns, ep_advantages in zip(
                    rollout_states,
                    rollout_actions,
                    rollout_log_probs,
                    rollout_returns,
                    rollout_advantages,
                ):
                    ppo_update(
                        model,
                        optimizer,
                        ep_states,
                        ep_actions,
                        ep_log_probs,
                        ep_returns,
                        ep_advantages,
                        clip_eps=0.2,
                        ppo_epochs=4,
                        #seq_len=8,
                    )

                # Clear buffer
                rollout_states = []
                rollout_actions = []
                rollout_log_probs = []
                rollout_returns = []
                rollout_advantages = []
                timestep_counter = 0

            # === Track metrics ===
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

        # === Save metrics for this curriculum stage ===
        np.save(
            f"rewards_obs{obstacles}_nomem.npy",
            np.array(reward_history),
        )
        np.save(
            f"success_obs{obstacles}_nomem.npy",
            np.array(success_history),
        )
        np.save(
            f"length_obs{obstacles}_nomem.npy",
            np.array(length_history),
        )

    torch.save(model.state_dict(), "ppo.pth")
    print("\nTraining complete. Model saved as ppo.pth")


if __name__ == "__main__":
    train()