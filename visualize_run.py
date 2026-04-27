"""
visualize_run.py — Generate a GIF/MP4 of one drone episode on the gridworld.

Usage:
    python visualize_run.py                          # uses default model search
    python visualize_run.py --model-path models/model_ppo8_gs16.pth
    python visualize_run.py --grid-size 16 --n-obstacles 8 --output run.gif
    python visualize_run.py --output run.mp4         # saves as MP4 instead

Requirements:
    pip install matplotlib pillow
    (ffmpeg needed only for MP4 output)
"""

import os
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from PIL import Image
import io

from env import DroneGridEnv
from model import ActorCritic

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── colour palette ────────────────────────────────────────────────────────────
C_EMPTY     = "#F5F5F5"   # empty cell
C_OBSTACLE  = "#C62828"   # obstacle
C_GOAL      = "#2E7D32"   # goal
C_AGENT     = "#1565C0"   # current agent position
C_TRAIL     = "#90CAF9"   # visited cells (breadcrumb trail)
C_GRID      = "#BDBDBD"   # grid line colour


def _default_model_path(grid_size, model_dir="models"):
    candidates = [
        os.path.join(model_dir, f"model_ppo8_gs{grid_size}.pth"),
        os.path.join(model_dir, f"model_ppo16_gs{grid_size}.pth"),
        os.path.join(model_dir, f"model_ppo8_gs{grid_size}_l2.pth"),
        os.path.join(model_dir, f"model_ppo16.pth"),
        os.path.join(model_dir, "ppo_lstm.pth"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"No model checkpoint found in '{model_dir}'. "
        "Pass --model-path explicitly."
    )


def render_frame(
    grid: np.ndarray,
    agent_pos,
    goal_pos,
    visited: list,
    step: int,
    total_reward: float,
    grid_size: int,
    done: bool = False,
    success: bool = False,
    fig_px: int = 600,
) -> Image.Image:
    """Return a PIL Image of the current grid state."""

    fig, ax = plt.subplots(figsize=(fig_px / 100, fig_px / 100), dpi=100)
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect("equal")
    ax.axis("off")

    # ── background ────────────────────────────────────────────────────────────
    ax.set_facecolor(C_EMPTY)
    fig.patch.set_facecolor("#FFFFFF")

    # ── draw cells ────────────────────────────────────────────────────────────
    def rect(row, col, color, alpha=1.0, zorder=1):
        # grid coords: row 0 is top → flip y so row 0 renders at the top
        x = col
        y = grid_size - 1 - row
        ax.add_patch(
            mpatches.Rectangle(
                (x, y), 1, 1,
                linewidth=0,
                facecolor=color,
                alpha=alpha,
                zorder=zorder,
            )
        )

    # empty cell background
    for r in range(grid_size):
        for c in range(grid_size):
            rect(r, c, C_EMPTY)

    # trail
    for pos in visited:
        rect(pos[0], pos[1], C_TRAIL, alpha=0.6, zorder=2)

    # obstacles
    for r in range(grid_size):
        for c in range(grid_size):
            if grid[r, c] == 1:
                rect(r, c, C_OBSTACLE, zorder=3)

    # goal
    rect(goal_pos[0], goal_pos[1], C_GOAL, zorder=4)

    # agent
    rect(agent_pos[0], agent_pos[1], C_AGENT, zorder=5)

    # ── grid lines ────────────────────────────────────────────────────────────
    for i in range(grid_size + 1):
        ax.axhline(i, color=C_GRID, linewidth=0.4, zorder=6)
        ax.axvline(i, color=C_GRID, linewidth=0.4, zorder=6)

    # ── title / status ────────────────────────────────────────────────────────
    if done:
        status = "✓ Reached goal!" if success else "✗ Crashed / timeout"
        title_color = "#2E7D32" if success else "#C62828"
    else:
        status = ""
        title_color = "black"

    ax.set_title(
        f"Step {step:>4}  |  Reward {total_reward:+.3f}  {status}",
        fontsize=10,
        color=title_color,
        pad=6,
    )

    # ── legend ────────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color=C_AGENT,    label="Drone"),
        mpatches.Patch(color=C_GOAL,     label="Goal"),
        mpatches.Patch(color=C_OBSTACLE, label="Obstacle"),
        mpatches.Patch(color=C_TRAIL,    label="Trail"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=7,
        framealpha=0.8,
        bbox_to_anchor=(1.0, 1.0),
    )

    # ── convert to PIL ────────────────────────────────────────────────────────
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


def run_episode(model, env, max_steps=200, greedy=True):
    """Roll out one episode; return list of frames + metadata."""
    state, _ = env.reset()
    hidden = None
    done = False
    total_reward = 0.0
    step = 0
    success = False

    frames = []
    visited = []

    while not done:
        visited.append(tuple(env.agent_pos.copy()))

        img = render_frame(
            grid=env.grid.copy(),
            agent_pos=env.agent_pos.copy(),
            goal_pos=env.goal_pos.copy(),
            visited=list(visited),
            step=step,
            total_reward=total_reward,
            grid_size=env.grid_size,
        )
        frames.append(img)

        if model.use_lstm:
            state_t = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(device)
        else:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _, hidden = model(state_t, hidden)

        if greedy:
            action = torch.argmax(logits.squeeze(0)).item()
        else:
            dist = torch.distributions.Categorical(logits=logits.squeeze())
            action = dist.sample().item()

        state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        done = terminated or truncated
        success = bool(info.get("success", 0))

        if done:
            visited.append(tuple(env.agent_pos.copy()))
            img = render_frame(
                grid=env.grid.copy(),
                agent_pos=env.agent_pos.copy(),
                goal_pos=env.goal_pos.copy(),
                visited=list(visited),
                step=step,
                total_reward=total_reward,
                grid_size=env.grid_size,
                done=True,
                success=success,
            )
            # Hold the final frame a bit longer
            frames.extend([img] * 8)

    return frames, step, total_reward, success


def save_gif(frames, path, fps=8):
    durations = [int(1000 / fps)] * len(frames)
    # Longer pause on the last frame
    durations[-1] = 2000
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
    print(f"GIF saved → {path}  ({len(frames)} frames, {fps} fps)")


def save_mp4(frames, path, fps=8):
    import matplotlib.animation as animation

    fig, ax = plt.subplots()
    ax.axis("off")
    im = ax.imshow(frames[0])

    def update(frame):
        im.set_data(frame)
        return [im]

    ani = animation.FuncAnimation(
        fig, update, frames=frames, interval=1000 / fps, blit=True
    )
    ani.save(path, writer="ffmpeg", fps=fps)
    plt.close(fig)
    print(f"MP4 saved → {path}  ({len(frames)} frames, {fps} fps)")


def main():
    parser = argparse.ArgumentParser(
        description="Visualise one drone episode as a GIF or MP4."
    )
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to trained model .pth file")
    parser.add_argument("--model-dir", type=str, default="models",
                        help="Directory to search for checkpoints")
    parser.add_argument("--grid-size", type=int, default=16,
                        choices=[16, 32, 64])
    parser.add_argument("--n-obstacles", type=int, default=8,
                        help="Number of obstacles in the environment")
    parser.add_argument("--output", type=str, default=None,
                        help="Output filename (use .gif or .mp4); defaults to video/<model>_gs<N>_obs<N>.gif")
    parser.add_argument("--fps", type=int, default=8,
                        help="Frames per second")
    parser.add_argument("--fig-px", type=int, default=600,
                        help="Frame size in pixels (square)")
    parser.add_argument("--stochastic", action="store_true",
                        help="Sample actions instead of greedy argmax")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    # ── load model ────────────────────────────────────────────────────────────
    if args.model_path is None:
        args.model_path = _default_model_path(args.grid_size, args.model_dir)
    print(f"Loading model: {args.model_path}")

    checkpoint = torch.load(args.model_path, map_location=device, weights_only=True)
    use_lstm = any("lstm" in k for k in checkpoint.keys())
    print(f"  → use_lstm={use_lstm}")

    model = ActorCritic(input_dim=6, use_lstm=use_lstm).to(device)
    model.load_state_dict(checkpoint)
    model.eval()

    # ── run episode ───────────────────────────────────────────────────────────
    env = DroneGridEnv(grid_size=args.grid_size, n_obstacles=args.n_obstacles)
    print(f"Running episode (grid={args.grid_size}x{args.grid_size}, "
          f"obstacles={args.n_obstacles}) …")

    frames, steps, total_reward, success = run_episode(
        model, env,
        greedy=not args.stochastic,
    )

    print(f"Episode finished: steps={steps}, "
          f"reward={total_reward:.3f}, success={success}")

    # ── save output ───────────────────────────────────────────────────────────
    # Build default filename from model stem + grid size + obstacles
    if args.output is None:
        model_stem = os.path.splitext(os.path.basename(args.model_path))[0]
        args.output = f"{model_stem}_gs{args.grid_size}_obs{args.n_obstacles}.gif"

    basename = os.path.basename(args.output)
    ext = os.path.splitext(basename)[1].lower()
    if not ext:
        basename += ".gif"
        ext = ".gif"

    os.makedirs("video", exist_ok=True)
    output_path = os.path.join("video", basename)

    if ext == ".mp4":
        save_mp4(frames, output_path, fps=args.fps)
    else:
        save_gif(frames, output_path, fps=args.fps)


if __name__ == "__main__":
    main()