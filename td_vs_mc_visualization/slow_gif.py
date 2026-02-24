from PIL import Image, ImageSequence

input_gif = "combined_small.gif"
output_gif = "combined_slow.gif"

gif = Image.open(input_gif)

frames = [frame.copy() for frame in ImageSequence.Iterator(gif)]

frames[0].save(
    output_gif,
    save_all=True,
    append_images=frames[1:],
    duration=900,   # milliseconds per frame → slower
    loop=0
)
