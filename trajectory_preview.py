"""Side-by-side RGB and instance-mask previews for a camera trajectory."""
import colorsys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def color_instances(labels):
    rgb = np.full((*labels.shape, 3), (30, 34, 41), dtype=np.uint8)
    for instance in np.unique(labels[labels > 0]):
        hue = (int(instance) * 0.61803398875) % 1
        color = colorsys.hsv_to_rgb(hue, 0.68, 0.96)
        rgb[labels == instance] = [round(channel * 255) for channel in color]
    return rgb


def save_preview(out, scene, columns, steps):
    """Render a GIF and a midpoint PNG from synchronized RGB and mask frames.

    Each column is (title, RGB frames as uint8 HWC arrays, instance maps,
    per-frame captions). Invalid camera frames use None for RGB and masks.
    """
    out.mkdir(parents=True, exist_ok=True)
    reference = columns[0][1]
    height, width = reference[0].shape[:2]
    frame_count = len(reference)
    gap, margin, header, label, caption = 8, 12, 42, 24, 50
    canvas_width = len(columns) * (width + gap) - gap + 2 * margin
    canvas_height = header + label + 2 * height + gap + caption
    font = ImageFont.load_default()
    frames = []
    for frame in range(frame_count):
        canvas = Image.new("RGB", (canvas_width, canvas_height), "#11151c")
        draw = ImageDraw.Draw(canvas)
        draw.text((margin, 9), f"Scene {scene}  |  trajectory frame {frame + 1}/{frame_count}  |  final views after {steps} optimizer steps",
                  fill="#f3f5f7", font=font)
        for col, (title, images, masks, captions) in enumerate(columns):
            x = margin + col * (width + gap)
            y = header + label
            draw.text((x, header), title, fill="#f3f5f7", font=font)
            if images[frame] is None:
                draw.text((x + 8, y + 12), "Invalid view", fill="#f5b5a9", font=font)
            else:
                canvas.paste(Image.fromarray(images[frame]), (x, y))
                canvas.paste(Image.fromarray(color_instances(masks[frame])), (x, y + height + gap))
            draw.multiline_text((x, y + 2 * height + gap + 8), captions[frame],
                                fill="#dbe4ed", font=font, spacing=4)
        frames.append(canvas)

    stem = out / f"scene_{scene:03d}"
    frames[frame_count // 2].save(stem.with_suffix(".png"))
    frames[0].save(stem.with_suffix(".gif"), save_all=True, append_images=frames[1:],
                   duration=160, loop=0)
