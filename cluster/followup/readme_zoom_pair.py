# README figure source: one CarDD training photo as the detector first saw it (a close-up), and the
# same photo zoomed out the way the follow-up run trained on it. Saves plain photos with the
# damage outlined; the side-by-side layout is drawn locally.
import os

os.environ.setdefault("RUN_MODE", "last")
os.environ["ZOOM"] = "1"

import numpy as np
from PIL import Image, ImageDraw
from train_detector_followup import ZOOM_FILL, CarDDDataset, find_split

PHOTO_INDEX = 1200  # silver car, dented front bumper: the closest look to a listing photo
CANVAS_SCALE = 3.0  # inside the follow-up's 1x to 4x range
OUTLINE = (46, 143, 120)

dataset = CarDDDataset(*find_split("train"), None)
image, target = dataset[PHOTO_INDEX]
photo = image.permute(1, 2, 0).numpy().astype(np.uint8)
damage = target["masks"].numpy().any(axis=0)
assert damage.any(), f"train #{PHOTO_INDEX} has no damage outline"


def outlined(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    # Draw the edge of the hand-drawn damage outline, 4 px wide, so it reads at README size.
    picture = Image.fromarray(rgb.copy())
    edge = mask & ~np.roll(mask, 4, 0) | mask & ~np.roll(mask, -4, 0) | mask & ~np.roll(mask, 4, 1) | mask & ~np.roll(mask, -4, 1)
    pixels = np.array(picture)
    pixels[edge] = OUTLINE
    return Image.fromarray(pixels)


close_up = outlined(photo, damage)
height, width = photo.shape[:2]
canvas = Image.new("RGB", (int(width * CANVAS_SCALE), int(height * CANVAS_SCALE)), ZOOM_FILL)
canvas.paste(close_up, (int(width * 1.4), int(height * 1.1)))
close_up.save("readme_closeup.png")
canvas.save("readme_zoomed_out.png")
print("saved", close_up.size, canvas.size)
