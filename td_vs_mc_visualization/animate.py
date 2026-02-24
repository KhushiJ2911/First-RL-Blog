import matplotlib.pyplot as plt
import seaborn as sns
import imageio
import os

def make_gif(snaps, name):
    os.makedirs("frames", exist_ok=True)
    frame_paths = []

    plt.figure()

    for i, V in enumerate(snaps):
        plt.clf()
        sns.heatmap(
            V.reshape(4,4),
            annot=False,
            cmap="viridis",
            vmin=0,
            vmax=1
        )
        path = f"frames/{name}_{i}.png"
        plt.savefig(path)
        frame_paths.append(path)

    gif_path = f"{name}.gif"
    images = [imageio.imread(p) for p in frame_paths]
    imageio.mimsave(gif_path, images, fps=3)

    plt.close()
    return gif_path
