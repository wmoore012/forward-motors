# Qwen3.5-9B damage screener, version 2: a score per photo instead of a yes/no reply,
# from the whole photo (shrunk to 1,024 px, as in v1) and from 4 zoomed-in tiles.
# Same prompt and model as v1. The screener never sees our labels.

import csv
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "Qwen/Qwen3.5-9B"
PHOTO_DIR = Path("gsa_listing_photos")
LIMIT = int(os.environ.get("SCREEN_LIMIT", "0"))  # 0 means every photo
SHARD_INDEX = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
SHARD_COUNT = int(os.environ.get("SHARD_COUNT", "1"))
OUT_PATH = Path(f"scores_{SHARD_INDEX}.csv")
MAX_SIDE_PX = 1024  # v1's cap, which kept the 4K photos inside a 24 GB card
TILE_GRID = 2  # 2 x 2 tiles, each a quarter of the photo at up to twice v1's detail
TILE_OVERLAP = 0.10  # so a dent on a tile edge is whole in at least one tile

# WARNING: keep this byte for byte the same as v1's prompt. v2 changes how we read the
# answer and what the model sees, not what we ask; otherwise v1 and v2 can't be compared.
PROMPT = """You are checking a used-vehicle auction listing photo for visible damage.

Damage COUNTS: a dent or crease, a scrape through the paint (bumper streaks and scuffs count),
a cracked or broken bumper or trim, broken glass, a broken light, a flat tire, or a missing part.

Does NOT count: dirt or snow, glare or reflections, stickers, rock chips smaller than a pencil
eraser, surface rust (rust holes do count), normal tire wear.

Answer with only this JSON and nothing else:
{"damage": "yes" or "no", "where": "a few words on where, or empty"}"""
# The reply is started for the model, so the very next token is its yes or no.
ANSWER_PREFIX = '{"damage": "'


def shrink(image: Image.Image) -> Image.Image:
    copy = image.copy()
    copy.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))  # keeps the shape; never enlarges
    return copy


def tiles(image: Image.Image) -> list[Image.Image]:
    width, height = image.size
    tile_w = width / TILE_GRID * (1 + TILE_OVERLAP)
    tile_h = height / TILE_GRID * (1 + TILE_OVERLAP)
    crops = []
    for row in range(TILE_GRID):
        for col in range(TILE_GRID):
            left = min(col * width / TILE_GRID, width - tile_w)
            top = min(row * height / TILE_GRID, height - tile_h)
            box = (round(left), round(top), round(left + tile_w), round(top + tile_h))
            crops.append(shrink(image.crop(box)))
    return crops


def answer_token_ids(processor) -> tuple[int, int]:
    tokenizer = processor.tokenizer
    yes_ids = tokenizer.encode("yes", add_special_tokens=False)
    no_ids = tokenizer.encode("no", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError(f"Expected one token each for yes/no, got {yes_ids} and {no_ids}.")
    return yes_ids[0], no_ids[0]


@torch.inference_mode()
def probability_of_yes(model, processor, image: Image.Image, yes_id: int, no_id: int) -> float:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    # WARNING: Qwen3.5 thinks by default. The prefix only lands on the answer with thinking off.
    prompt_text = processor.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(
        text=[prompt_text + ANSWER_PREFIX], images=[image], return_tensors="pt"
    ).to(model.device)
    logits = model(**inputs).logits[0, -1].float()
    pair = torch.stack([logits[yes_id], logits[no_id]])
    return float(torch.softmax(pair, dim=0)[0])


def main() -> None:
    if not torch.cuda.is_available():
        sys.exit("No GPU visible. This job needs the Titan RTX.")
    photos = sorted(PHOTO_DIR.glob("*.jpg"))
    if not photos:
        sys.exit(f"No photos found in {PHOTO_DIR.resolve()}")
    if LIMIT:
        photos = photos[:LIMIT]
    photos = photos[SHARD_INDEX::SHARD_COUNT]

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"photos: {len(photos)}  model: {MODEL_ID}  fp16  thinking off  views: full + {TILE_GRID**2} tiles")
    load_start = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="cuda:0"
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    yes_id, no_id = answer_token_ids(processor)
    print(f"loaded in {time.time() - load_start:.0f}s")

    with OUT_PATH.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["photo_id", "view", "p_yes", "seconds", "width", "height"])
        for number, photo_path in enumerate(photos, start=1):
            original = Image.open(photo_path).convert("RGB")
            views = [("full", shrink(original))]
            views += [(f"tile{i}", tile) for i, tile in enumerate(tiles(original))]
            summary = []
            for view_name, view in views:
                start = time.time()
                p_yes = probability_of_yes(model, processor, view, yes_id, no_id)
                seconds = time.time() - start
                writer.writerow([photo_path.stem, view_name, f"{p_yes:.5f}", f"{seconds:.2f}", *view.size])
                summary.append(f"{p_yes:.2f}")
            handle.flush()
            print(f"{number:>3}/{len(photos)} {photo_path.stem:<9} {original.size[0]}x{original.size[1]} {' '.join(summary)}")

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    print(f"peak GPU memory: {peak_gb:.1f} GB")


if __name__ == "__main__":
    main()
