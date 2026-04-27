import os
import numpy as np
import matplotlib.pyplot as plt


def moving_average(data, window=100):
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode="valid")


def load_all(curriculum):
    rewards_all = {}
    success_all = {}
    lengths_all = {}

    for obs in curriculum:
        rewards_all[obs] = moving_average(np.load(f"rewards_obs{obs}.npy"))
        success_all[obs] = moving_average(np.load(f"success_obs{obs}.npy"))
        lengths_all[obs] = moving_average(np.load(f"length_obs{obs}.npy"))

    return rewards_all, success_all, lengths_all


def plot_individual_with_consistent_scale(data_dict, ylabel, title, filename, save_dir):
    plt.figure(figsize=(8, 5))

    # Determine global y-axis range
    all_values = np.concatenate(list(data_dict.values()))
    ymin, ymax = np.min(all_values), np.max(all_values)

    for obs, data in data_dict.items():
        plt.plot(data, label=f"{obs} obstacles")

    plt.ylim(ymin, ymax)
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{filename}", dpi=300)
    plt.close()


def main():
    curriculum = [1, 4, 8, 16, 32]
    #curriculum = [1]
    save_dir = "plots"
    os.makedirs(save_dir, exist_ok=True)

    rewards_all, success_all, lengths_all = load_all(curriculum)

    # Combined comparison plots
    plot_individual_with_consistent_scale(
        rewards_all,
        ylabel="Average Reward (100-episode MA)",
        title="Reward Comparison Across Obstacles",
        filename="reward_comparison.png",
        save_dir=save_dir,
    )

    plot_individual_with_consistent_scale(
        success_all,
        ylabel="Success Rate (100-episode MA)",
        title="Success Rate Comparison Across Obstacles",
        filename="success_comparison.png",
        save_dir=save_dir,
    )

    plot_individual_with_consistent_scale(
        lengths_all,
        ylabel="Episode Length (100-episode MA)",
        title="Episode Length Comparison Across Obstacles",
        filename="length_comparison.png",
        save_dir=save_dir,
    )

    print("Saved comparison plots to 'plots/' directory.")


if __name__ == "__main__":
    main()