from PIL import Image
import imageio

input_gif = "combined_value_propagation_labeled_2x4.gif"
output_gif = "combined_small.gif"

reader = imageio.get_reader(input_gif)

frames = []

skip = 2   # keep every 2nd frame → huge size drop

for i, frame in enumerate(reader):
    if i % skip != 0:
        continue

    img = Image.fromarray(frame)

    # shrink but keep colors
    img = img.resize((img.width // 2, img.height // 2), Image.BILINEAR)

    frames.append(img)

imageio.mimsave(output_gif, frames, duration=0.45)
