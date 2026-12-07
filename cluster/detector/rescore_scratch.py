# Re-score the from-scratch run on CarDD's test photos with its final best checkpoint.
# The first evaluation (job 26014, 23:09) started before scratch training finished
# (best.pt last written 23:19), so it scored the epoch-10 checkpoint, not the epoch-12 best.
# This is a labeled second look at the test photos for this one baseline run.

import json
import os
from pathlib import Path

os.environ.setdefault("RUN_MODE", "scratch")

import torch
from evaluate_detector import best_validation, load_model
from train_detector import CarDDDataset, coco_scores, find_split, make_transforms

device = torch.device("cuda")
best = best_validation("scratch")
print(f"scratch best on validation: epoch {best['epoch']}, mask AP {best['mask_AP']}")
test_set = CarDDDataset(*find_split("test"), make_transforms(train=False))
scores = coco_scores(load_model("scratch", device), test_set, device)
print(f"scratch on test, final checkpoint: {scores}")
Path("runs/scratch_test_rescore.json").write_text(
    json.dumps({"validation_best": best, "test": scores}, indent=2, default=float)
)
