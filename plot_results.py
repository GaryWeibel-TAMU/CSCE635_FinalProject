import numpy as np
import matplotlib.pyplot as plt
import os



DATA_DIR = "data"
GRAPH_DIR = "graphs"
VARIANTS = ["nomem", "ppo8", "ppo8_l2", "ppo16"]
COLORS = {"nomem": "#4CAF50", "ppo8": "#2196F3", "ppo8_l2": "#9C27B0", "ppo16": "#FF5722"}
WINDOW = 100


def smooth(x, window=WINDOW):
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")


def load(metric, obstacles, tag, grid_size, data_dir=DATA_DIR):
    path = os.path.join(
        data_dir,
        f"{metric}_obs{obstacles}_{tag}_gs{grid_size}.npy"
    )

    # Special case for l2 tags: convert ppo8_l2 -> ppo8_gs32_l2 format
    if not os.path.exists(path) and "_l2" in tag:
        base = tag.replace("_l2", "")
        path = os.path.join(
            data_dir,
            f"{metric}_obs{obstacles}_{base}_gs{grid_size}_l2.npy"
        )

    if not os.path.exists(path):
        return None

    return np.load(path)

def get_curriculum(grid_size):
    if grid_size == 16:
        return [1, 4, 8, 16, 32]
    elif grid_size == 32:
        return [1, 4, 8, 16, 32, 64, 128, 256]
    else:  # grid_size == 64
        return [1, 4, 8, 16, 32, 64, 128, 256, 512]


def plot_metric(metric, ylabel, title_prefix, grid_size=16, data_dir=DATA_DIR, graph_dir=GRAPH_DIR):
    curriculum = get_curriculum(grid_size)

    fig, axes = plt.subplots(
        1,
        len(curriculum),
        figsize=(4 * len(curriculum), 4),
        sharey=True
    )

    fig.suptitle(
        f"{title_prefix} — PPO8 vs PPO16 (Grid {grid_size}x{grid_size})",
        fontsize=13,
        fontweight="bold"
    )

    if len(curriculum) == 1:
        axes = [axes]

    for ax, obs in zip(axes, curriculum):
        for tag in VARIANTS:
            data = load(metric, obs, tag, grid_size, data_dir=data_dir)
            if data is None:
                continue

            smoothed = smooth(data)
            episodes = np.arange(len(smoothed)) + (WINDOW // 2)

            ax.plot(
                episodes,
                smoothed,
                label=tag.upper(),
                color=COLORS[tag],
                linewidth=1.5
            )

        ax.set_title(f"{obs} obstacle{'s' if obs > 1 else ''}")
        ax.set_xlabel("Episode")

        if ax == axes[0]:
            ax.set_ylabel(ylabel)

        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    os.makedirs(graph_dir, exist_ok=True)

    fname = os.path.join(graph_dir, f"compare_{metric}_gs{grid_size}.png")
    plt.savefig(fname, dpi=150)

    print(f"Saved {fname}")
    plt.show()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--grid-size",
        type=int,
        default=16,
        choices=[16, 32, 64],
        help="Grid size of the data to plot",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DATA_DIR,
        help="Directory containing training metric files",
    )
    parser.add_argument(
        "--graph-dir",
        type=str,
        default=GRAPH_DIR,
        help="Directory to save comparison graphs",
    )
    args = parser.parse_args()

    plot_metric("success", "Success Rate", "Success Rate", grid_size=args.grid_size, data_dir=args.data_dir, graph_dir=args.graph_dir)
    plot_metric("rewards", "Total Reward", "Reward", grid_size=args.grid_size, data_dir=args.data_dir, graph_dir=args.graph_dir)
    plot_metric("length", "Episode Length", "Episode Length", grid_size=args.grid_size, data_dir=args.data_dir, graph_dir=args.graph_dir)