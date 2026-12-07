# Score the two follow-up detectors (test plan section 10) once: CarDD test mask AP, and the
# top damage score on each labeled GSA photo, prepared exactly as for the original detector.
# Usage: python eval_followup.py last_aug last_zoom

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RUN_MODE", "last")  # read at import by the training module; unused here

import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from train_detector_followup import CarDDDataset, coco_scores, find_split, make_transforms

RUNS = Path("runs")
GSA_PHOTOS = Path.home() / "jobs/gsa_screen/gsa_listing_photos"
GSA_LABELS = Path.home() / "jobs/detector/labels.csv"
MAX_SIDE_PX = 1024  # the same shrink as the original detector's GSA run


def load_model(run_name: str, device) -> torch.nn.Module:
    model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=91)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, 7)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        model.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 7)
    model.load_state_dict(torch.load(RUNS / run_name / "best.pt", map_location=device))
    return model.to(device).eval()


@torch.inference_mode()
def gsa_top_scores(model, device) -> dict[str, float]:
    with GSA_LABELS.open() as handle:
        labels = {row["photo_id"]: row["label"] for row in csv.DictReader(handle)}
    scores = {}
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
        scores[photo_id] = float(output["scores"].max()) if len(output["scores"]) else 0.0
    return scores


def main(run_names: list[str]) -> None:
    device = torch.device("cuda")
    test_set = CarDDDataset(*find_split("test"), make_transforms(train=False))
    for run in run_names:
        history = json.loads((RUNS / run / "history.json").read_text())
        if len(history) != 12:
            raise ValueError(f"{run} has {len(history)} epochs; expected 12. Is training finished?")
        best = max(history, key=lambda epoch: epoch["mask_AP"])
        model = load_model(run, device)
        # WARNING: CarDD test is scored once per follow-up run, here, never to pick a run.
        result = {"validation_best": best, "test": coco_scores(model, test_set, device),
                  "gsa_top_score": gsa_top_scores(model, device)}
        (RUNS / run / "followup_eval.json").write_text(json.dumps(result, indent=1, default=float))
        print(f"{run}: validation {best['mask_AP']} (epoch {best['epoch']}), test {result['test']}, "
              f"{len(result['gsa_top_score'])} GSA photos scored")


if __name__ == "__main__":
    main(sys.argv[1:])
