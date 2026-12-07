# Ask Qwen3.5-9B whether each GSA listing photo shows damage, using the Easy Review rule.
# The screener never sees our labels; score_screen.py compares against them afterward.

import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "Qwen/Qwen3.5-9B"
PHOTO_DIR = Path("gsa_listing_photos")
LIMIT = int(os.environ.get("SCREEN_LIMIT", "0"))  # 0 means every photo
# One Slurm array task per shard, so 4 GPUs split the photos (about 22 s a photo on one GPU).
SHARD_INDEX = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
SHARD_COUNT = int(os.environ.get("SHARD_COUNT", "1"))
OUT_PATH = Path(f"screen_results_{SHARD_INDEX}.csv")
MAX_NEW_TOKENS = 96
GPU_MEMORY_CEILING_GB = 22
# Every photo is shrunk to this long side first. Full-size fleet photos ran a 24 GB card out of memory.
MAX_SIDE_PX = 1024

# Same rule as the Easy Review app, so the screener and our labels mean the same thing.
PROMPT = """You are checking a used-vehicle auction listing photo for visible damage.

Damage COUNTS: a dent or crease, a scrape through the paint (bumper streaks and scuffs count),
a cracked or broken bumper or trim, broken glass, a broken light, a flat tire, or a missing part.

Does NOT count: dirt or snow, glare or reflections, stickers, rock chips smaller than a pencil
eraser, surface rust (rust holes do count), normal tire wear.

Answer with only this JSON and nothing else:
{"damage": "yes" or "no", "where": "a few words on where, or empty"}"""

JSON_PATTERN = re.compile(r"\{.*?\}", re.DOTALL)


# Pull {"damage": ..., "where": ...} out of the reply; anything else is an error, never a "no".
def parse_reply(reply: str) -> tuple[str, str]:
    match = JSON_PATTERN.search(reply)
    if match is None:
        return "error", ""
    try:
        answer = json.loads(match.group(0))
    except json.JSONDecodeError:
        return "error", ""
    damage = str(answer.get("damage", "")).strip().lower()
    if damage not in {"yes", "no"}:
        return "error", ""
    return damage, str(answer.get("where", "")).strip()


def ask_about_photo(model, processor, photo_path: Path) -> str:
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
        }
    ]
    # WARNING: Qwen3.5 thinks by default. Leaving it on adds hundreds of tokens per photo.
    prompt_text = processor.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False
    )
    image = Image.open(photo_path).convert("RGB")
    image.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))  # keeps the shape; never enlarges
    inputs = processor(text=[prompt_text], images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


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
    print(f"photos: {len(photos)}  model: {MODEL_ID}  fp16  thinking off  max side {MAX_SIDE_PX}px")
    load_start = time.time()
    # The Titan RTX is a Turing card with no bf16, so the model runs in fp16.
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="cuda:0"
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print(f"loaded in {time.time() - load_start:.0f}s")

    with OUT_PATH.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["photo_id", "damage", "where", "seconds", "raw_reply"])
        for number, photo_path in enumerate(photos, start=1):
            start = time.time()
            reply = ask_about_photo(model, processor, photo_path)
            seconds = time.time() - start
            damage, where = parse_reply(reply)
            writer.writerow([photo_path.stem, damage, where, f"{seconds:.2f}", reply])
            handle.flush()
            print(f"{number:>3}/{len(photos)} {photo_path.stem:<9} {damage:<5} {seconds:5.1f}s {where}")

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    print(f"peak GPU memory: {peak_gb:.1f} GB (ceiling {GPU_MEMORY_CEILING_GB} GB)")


if __name__ == "__main__":
    main()
