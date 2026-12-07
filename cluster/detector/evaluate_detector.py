# Score detector checkpoints once on CarDD's 374 test photos, then try the chosen one on our
# 400 labeled GSA listing photos. Run only after training is done and the choice is logged.
# Usage: python evaluate_detector.py

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("RUN_MODE", "last")  # train_detector reads it at import; unused here

import numpy as np
import torch
import torchvision
from train_detector import CarDDDataset, coco_scores, find_split, make_transforms

from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

RUNS = Path("runs")
GSA_PHOTOS = Path.home() / "jobs/gsa_screen/gsa_listing_photos"
GSA_LABELS = Path("labels.csv")
# A photo counts as "damage" if any detection scores at least this. 0.5 is torchvision's usual
# cutoff, fixed here before looking at GSA results. CarDD validation can't set it, because
# every CarDD photo shows damage, so it has no clean photos to measure false alarms on.
DAMAGE_SCORE = 0.5
MAX_SIDE_PX = 1024  # the same shrink as the Qwen screener, so the 4K fleet photos fit


def load_model(run_name: str, device) -> torch.nn.Module:
    model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=91)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, 7)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        model.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 7)
    model.load_state_dict(torch.load(RUNS / run_name / "best.pt", map_location=device))
    return model.to(device).eval()


def best_validation(run_name: str) -> dict:
    history = json.loads((RUNS / run_name / "history.json").read_text())
    return max(history, key=lambda epoch: epoch["mask_AP"])


@torch.inference_mode()
def gsa_first_look(model, device) -> dict:
    with GSA_LABELS.open() as handle:
        labels = {row["photo_id"]: row["label"] for row in csv.DictReader(handle)}
    top_scores = {}
    for photo_id, label in labels.items():
        if label not in {"damage", "clean"}:
            continue
        image = torchvision.io.read_image(str(GSA_PHOTOS / f"{photo_id}.jpg"),
                                          torchvision.io.ImageReadMode.RGB)
        scale = MAX_SIDE_PX / max(image.shape[1:])
        if scale < 1:
            image = torchvision.transforms.functional.resize(
                image, [round(image.shape[1] * scale), round(image.shape[2] * scale)], antialias=True)
        output = model([image.float().div(255).to(device)])[0]
        top_scores[photo_id] = float(output["scores"].max()) if len(output["scores"]) else 0.0
    damaged = [p for p in top_scores if labels[p] == "damage"]
    clean = [p for p in top_scores if labels[p] == "clean"]
    caught = [p for p in damaged if top_scores[p] >= DAMAGE_SCORE]
    flagged = [p for p in clean if top_scores[p] >= DAMAGE_SCORE]
    return {"damage_score": DAMAGE_SCORE, "damaged": len(damaged), "caught": len(caught),
            "clean": len(clean), "clean_flagged": len(flagged),
            "missed": sorted(set(damaged) - set(caught)), "top_scores": top_scores}


def main():
    device = torch.device("cuda")
    candidates = ["frozen", "last", "all"]
    validation = {run: best_validation(run) for run in candidates + ["scratch"]}
    chosen = max(candidates, key=lambda run: validation[run]["mask_AP"])
    print(f"chosen on validation: {chosen} ({validation[chosen]})")

    test_set = CarDDDataset(*find_split("test"), make_transforms(train=False))
    results = {"chosen": chosen, "validation": validation, "test": {}}
    # WARNING: test is scored once, for the chosen run and the from-scratch baseline only.
    for run in [chosen, "scratch"]:
        results["test"][run] = coco_scores(load_model(run, device), test_set, device)
        print(f"test {run}: {results['test'][run]}")

    results["gsa"] = gsa_first_look(load_model(chosen, device), device)
    gsa = results["gsa"]
    print(f"GSA: caught {gsa['caught']}/{gsa['damaged']}, "
          f"flagged {gsa['clean_flagged']}/{gsa['clean']} clean at score >= {DAMAGE_SCORE}")
    (RUNS / "evaluation.json").write_text(json.dumps(results, indent=2, default=float))
    print("saved runs/evaluation.json")


if __name__ == "__main__":
    main()
