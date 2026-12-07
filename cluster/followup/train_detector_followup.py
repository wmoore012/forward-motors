# Fine-tune Mask R-CNN on CarDD (test plan sections 7 and 10, proposal Q3).
# Follow-up copy of train_detector.py: adds ZOOM=1 (test plan section 10), nothing else changed.
# One run per call. RUN_MODE picks how much of the COCO-pretrained network learns:
#   frozen  = backbone frozen, only the detection heads learn
#   last    = the last 3 backbone stages learn too
#   all     = everything learns
#   scratch = no pretraining at all (the proposal's "does pretraining help?" baseline)
# Validation (810 photos) picks the best epoch. The 374 test photos are scored later, once, in
# evaluate_detector.py, so no run is chosen by looking at test.

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms import v2 as T
from torchvision import tv_tensors

RUN_MODE = os.environ["RUN_MODE"]
AUGMENT = os.environ.get("AUGMENT", "0") == "1"
ZOOM = os.environ.get("ZOOM", "0") == "1"
if AUGMENT and ZOOM:
    raise ValueError("Set AUGMENT or ZOOM, not both: each follow-up changes one thing.")
# Neutral gray canvas around zoomed-out photos.
ZOOM_FILL = (124, 116, 104)
ZOOM_SIDE_RANGE = (1.0, 4.0)  # canvas up to 4x wider than the photo
ZOOM_PROBABILITY = 0.5  # half the photos stay close-ups
EPOCHS = int(os.environ.get("EPOCHS", "12"))
CARDD_ROOT = Path(os.environ["CARDD_ROOT"])
SEED = 42
BATCH_SIZE = 4
CLASS_COUNT = 7  # 6 CarDD damage types + background
TRAINABLE_LAYERS = {"frozen": 0, "last": 3, "all": 5, "scratch": 5}
RUN_NAME = f"{RUN_MODE}{'_aug' if AUGMENT else ''}{'_zoom' if ZOOM else ''}"
OUT = Path("runs") / RUN_NAME
OUT.mkdir(parents=True, exist_ok=True)


class CarDDDataset(torch.utils.data.Dataset):
    """
    CarDD in COCO format: one image, its damage boxes, class labels and pixel masks.
    Images with no annotations are kept, since a detector should also learn to stay quiet.
    """

    def __init__(self, image_dir: Path, annotation_file: Path, transforms):
        self.image_dir = image_dir
        self.coco = COCO(str(annotation_file))
        self.ids = sorted(self.coco.imgs)
        self.transforms = transforms

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        info = self.coco.imgs[image_id]
        image = torchvision.io.read_image(str(self.image_dir / info["file_name"]),
                                          torchvision.io.ImageReadMode.RGB)
        annotations = [a for a in self.coco.imgToAnns[image_id] if not a.get("iscrowd", 0)]
        height, width = info["height"], info["width"]
        boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                 for a in annotations]
        masks = np.stack([self.coco.annToMask(a) for a in annotations]) if annotations else \
            np.zeros((0, height, width), dtype=np.uint8)
        target = {
            "boxes": tv_tensors.BoundingBoxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                                              format="XYXY", canvas_size=(height, width)),
            "masks": tv_tensors.Mask(torch.from_numpy(masks)),
            "labels": torch.tensor([a["category_id"] for a in annotations], dtype=torch.int64),
            "image_id": image_id,
        }
        image = tv_tensors.Image(image)
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target


def make_transforms(train: bool):
    steps = [T.ToDtype(torch.float32, scale=True)]
    if train and AUGMENT:
        # Test plan: left-right flips, crops and brightness. Never upside down: cars aren't.
        steps = [
            T.RandomHorizontalFlip(0.5),
            T.RandomIoUCrop(),
            T.ColorJitter(brightness=0.3),
            T.ToDtype(torch.float32, scale=True),
            T.SanitizeBoundingBoxes(),
        ]
    if train and ZOOM:
        # Test plan section 10: zoom-out is the only change from the chosen recipe.
        steps = [
            T.RandomZoomOut(fill={tv_tensors.Image: ZOOM_FILL, "others": 0},
                            side_range=ZOOM_SIDE_RANGE, p=ZOOM_PROBABILITY),
            T.ToDtype(torch.float32, scale=True),
            T.SanitizeBoundingBoxes(),
        ]
    return T.Compose(steps)


def build_model():
    if RUN_MODE == "scratch":
        model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                         num_classes=CLASS_COUNT, trainable_backbone_layers=5)
        return model
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                     trainable_backbone_layers=TRAINABLE_LAYERS[RUN_MODE])
    # Swap COCO's 91-class heads for CarDD's 6 damage types plus background.
    box_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_features, CLASS_COUNT)
    mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_features, 256, CLASS_COUNT)
    return model


def collate(batch):
    return tuple(zip(*batch))


@torch.inference_mode()
def coco_scores(model, dataset, device) -> dict:
    # Mask AP and box AP on a dataset, the COCO way (AP averaged over overlap thresholds 0.5 to 0.95).
    model.eval()
    results = []
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, num_workers=4, collate_fn=collate)
    for images, targets in loader:
        outputs = model([image.to(device) for image in images])
        for output, target in zip(outputs, targets):
            masks = (output["masks"][:, 0] > 0.5).cpu().numpy().astype(np.uint8)
            for box, score, label, mask in zip(output["boxes"].cpu().tolist(),
                                               output["scores"].cpu().tolist(),
                                               output["labels"].cpu().tolist(), masks):
                rle = mask_utils.encode(np.asfortranarray(mask))
                rle["counts"] = rle["counts"].decode()
                results.append({"image_id": target["image_id"], "category_id": label,
                                "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                                "score": score, "segmentation": rle})
    if not results:
        return {"mask_AP": 0.0, "mask_AP50": 0.0, "box_AP": 0.0, "box_AP50": 0.0}
    scores = {}
    for kind in ("segm", "bbox"):
        evaluator = COCOeval(dataset.coco, dataset.coco.loadRes(results), kind)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        name = "mask" if kind == "segm" else "box"
        scores[f"{name}_AP"] = round(100 * evaluator.stats[0], 2)
        scores[f"{name}_AP50"] = round(100 * evaluator.stats[1], 2)
    return scores


def find_split(split: str) -> tuple[Path, Path]:
    # The Kaggle copy of CarDD: <root>/<split>.json (COCO format) next to <root>/<split>/ photos.
    image_dir, annotation = CARDD_ROOT / split, CARDD_ROOT / f"{split}.json"
    if not (image_dir.is_dir() and annotation.is_file()):
        raise FileNotFoundError(f"expected {image_dir}/ and {annotation} under CARDD_ROOT")
    return image_dir, annotation


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    print(f"run {RUN_NAME}: {EPOCHS} epochs on {torch.cuda.get_device_name(0)}")

    train_set = CarDDDataset(*find_split("train"), make_transforms(train=True))
    val_set = CarDDDataset(*find_split("val"), make_transforms(train=False))
    print(f"train {len(train_set)} photos, val {len(val_set)} photos")
    loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                                         num_workers=6, collate_fn=collate, drop_last=True)

    model = build_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
    # Drop the learning rate 10x at two-thirds and nine-tenths of training, the usual detection schedule.
    milestones = [int(EPOCHS * 2 / 3), int(EPOCHS * 0.9)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda")

    history, best = [], -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, total = time.time(), 0.0
        for step, (images, targets) in enumerate(loader):
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()}
                       for t in targets]
            # The first few hundred steps warm the learning rate up, so pretrained weights aren't wrecked.
            if epoch == 1 and step < 300:
                for group in optimizer.param_groups:
                    group["lr"] = 0.01 * (step + 1) / 300
            with torch.autocast("cuda", dtype=torch.float16):
                loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} at epoch {epoch}, step {step}")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
        scheduler.step()
        scores = coco_scores(model, val_set, device)
        history.append({"epoch": epoch, "train_loss": round(total / len(loader), 4),
                        "minutes": round((time.time() - start) / 60, 1), **scores})
        print(history[-1])
        if scores["mask_AP"] > best:
            best = scores["mask_AP"]
            torch.save(model.state_dict(), OUT / "best.pt")
        (OUT / "history.json").write_text(json.dumps(history, indent=2))

    print(f"best validation mask AP {best} -> {OUT / 'best.pt'}")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB")


if __name__ == "__main__":
    main()
