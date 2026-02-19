import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def pad_to_height(frame: np.ndarray, target_h: int) -> np.ndarray:
    h, w, c = frame.shape
    if h == target_h:
        return frame
    pad_top = (target_h - h) // 2
    pad_bottom = target_h - h - pad_top
    return np.pad(frame, ((pad_top, pad_bottom), (0, 0), (0, 0)), mode="constant", constant_values=255)


def combine_gifs(input_paths: list[Path], out_path: Path, fps: int):
    gif_frames = [imageio.mimread(p) for p in input_paths]
    max_len = max(len(frames) for frames in gif_frames)

    normalized = []
    for frames in gif_frames:
        if len(frames) < max_len:
            frames = list(frames) + [frames[-1]] * (max_len - len(frames))
        normalized.append(frames)

    combined = []
    for i in range(max_len):
        row = [np.asarray(frames[i])[..., :3] for frames in normalized]
        target_h = max(img.shape[0] for img in row)
        row = [pad_to_height(img, target_h) for img in row]
        combined.append(np.concatenate(row, axis=1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, combined, fps=fps)
    return out_path


def parse_args():
    parser = argparse.ArgumentParser(description="Combine multiple GIFs side-by-side.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--fps", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    input_paths = [Path(p).resolve() for p in args.inputs]
    out = Path(args.out).resolve()
    out_path = combine_gifs(input_paths=input_paths, out_path=out, fps=args.fps)
    print(f"Saved combined GIF: {out_path}")


if __name__ == "__main__":
    main()

