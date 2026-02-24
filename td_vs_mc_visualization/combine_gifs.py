from PIL import Image, ImageSequence, ImageDraw, ImageFont
import imageio

# Remove seed 0 → keep 1–4
seeds = [1, 2, 3, 4]

td_files = [f"td_seed_{i}.gif" for i in seeds]
mc_files = [f"mc_seed_{i}.gif" for i in seeds]

td_gifs = [Image.open(f) for f in td_files]
mc_gifs = [Image.open(f) for f in mc_files]

# Sync frame count
num_frames = min(
    min(g.n_frames for g in td_gifs),
    min(g.n_frames for g in mc_gifs)
)

# Fonts
try:
    font_title = ImageFont.truetype("arial.ttf", 30)
    font_label = ImageFont.truetype("arial.ttf", 40)
except:
    font_title = ImageFont.load_default()
    font_label = ImageFont.load_default()

combined_frames = []

for i in range(num_frames):
    td_imgs, mc_imgs = [], []

    for g in td_gifs:
        g.seek(i)
        td_imgs.append(g.copy())

    for g in mc_gifs:
        g.seek(i)
        mc_imgs.append(g.copy())

    w, h = td_imgs[0].size

    label_left = 120
    label_top = 70

    canvas = Image.new(
        "RGB",
        (label_left + w * 4, label_top + h * 2),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    # Column labels
    for idx, s in enumerate(seeds):
        draw.text(
            (label_left + idx * w + w // 3, 15),
            f"Seed {s}",
            fill="black",
            font=font_title
        )

    # Row labels
    draw.text((20, label_top + h // 2), "TD", fill="black", font=font_label)
    draw.text((20, label_top + h + h // 2), "MC", fill="black", font=font_label)

    # Paste TD
    for idx, img in enumerate(td_imgs):
        canvas.paste(img, (label_left + idx * w, label_top))

    # Paste MC
    for idx, img in enumerate(mc_imgs):
        canvas.paste(img, (label_left + idx * w, label_top + h))

    combined_frames.append(canvas)

imageio.mimsave(
    "combined_value_propagation_labeled_2x4.gif",
    combined_frames,
    duration=0.35
)
