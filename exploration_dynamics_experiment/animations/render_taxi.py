from typing import Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOCATIONS = {
    0: ("R", (0, 0), "#d62728"),
    1: ("G", (0, 4), "#2ca02c"),
    2: ("Y", (4, 0), "#ffbf00"),
    3: ("B", (4, 3), "#1f77b4"),
}

ACTION_NAMES = {
    0: "South",
    1: "North",
    2: "East",
    3: "West",
    4: "Pickup",
    5: "Dropoff",
}


def decode_taxi_state(state: int) -> Tuple[int, int, int, int]:
    dest_idx = state % 4
    state //= 4
    pass_loc = state % 5
    state //= 5
    taxi_col = state % 5
    state //= 5
    taxi_row = state
    return int(taxi_row), int(taxi_col), int(pass_loc), int(dest_idx)


def render_taxi_frame(
    state: int,
    step: int,
    title: str,
    epsilon: float,
    action: int | None = None,
    reward: float | None = None,
    cumulative_reward: float | None = None,
):
    taxi_row, taxi_col, pass_loc, dest_idx = decode_taxi_state(state)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)
    ax.set_aspect("equal")
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.grid(True, color="#bbbbbb", linewidth=1.0)
    ax.set_facecolor("#f8f8f8")
    ax.invert_yaxis()

    for idx, (label, (r, c), color) in LOCATIONS.items():
        x = c + 0.5
        y = r + 0.5
        ax.scatter([x], [y], s=420, c=color, alpha=0.35, edgecolors="none")
        marker_text = f"{label} (Dest)" if idx == dest_idx else label
        ax.text(x, y, marker_text, ha="center", va="center", fontsize=10, color="black", fontweight="bold")

    if pass_loc < 4:
        _, (pr, pc), _ = LOCATIONS[pass_loc]
        ax.text(pc + 0.5, pr + 0.25, "Passenger", ha="center", va="center", fontsize=9, color="#222222")
    else:
        ax.text(taxi_col + 0.5, taxi_row + 0.25, "Passenger", ha="center", va="center", fontsize=9, color="#222222")

    ax.scatter([taxi_col + 0.5], [taxi_row + 0.5], s=380, c="#111111", marker="s")
    ax.text(taxi_col + 0.5, taxi_row + 0.5, "Taxi", ha="center", va="center", fontsize=9, color="white", fontweight="bold")

    info_lines = [
        f"{title}",
        f"step={step}  epsilon={epsilon:.3f}",
    ]
    if action is not None:
        info_lines.append(f"action={ACTION_NAMES.get(action, str(action))}")
    if reward is not None:
        info_lines.append(f"reward={reward:.1f}")
    if cumulative_reward is not None:
        info_lines.append(f"return={cumulative_reward:.1f}")
    fig.suptitle(" | ".join(info_lines), fontsize=10, y=0.97)

    ax.set_xticklabels([])
    ax.set_yticklabels([])
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[..., :3]
    plt.close(fig)
    return frame
