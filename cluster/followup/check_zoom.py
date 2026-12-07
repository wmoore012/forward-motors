# Look at zoom-out before training on it: 6 CarDD training photos after RandomZoomOut and
# after Mask R-CNN's own resize, with boxes and masks drawn on, to check they still line up.
import os

os.environ.setdefault("RUN_MODE", "last")
os.environ["ZOOM"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.transforms import v2 as T
from torchvision import tv_tensors
from train_detector_followup import (
    ZOOM_FILL, ZOOM_SIDE_RANGE, CarDDDataset, find_split,
)

torch.manual_seed(7)
# p=1 here only so every example shows a zoomed photo; training uses p=0.5.
always_zoom = T.Compose([
    T.RandomZoomOut(fill={tv_tensors.Image: ZOOM_FILL, "others": 0}, side_range=ZOOM_SIDE_RANGE, p=1.0),
    T.ToDtype(torch.float32, scale=True),
    T.SanitizeBoundingBoxes(),
])
dataset = CarDDDataset(*find_split("train"), always_zoom)
resize = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=7).transform.eval()

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, index in zip(axes.flat, [3, 250, 700, 1200, 1900, 2600]):
    image, target = dataset[index]
    batch, targets = resize([image], [{k: v for k, v in target.items() if k != "image_id"}])
    shown = batch.tensors[0, :, : batch.image_sizes[0][0], : batch.image_sizes[0][1]]
    # Undo the ImageNet normalization so the photo looks like a photo.
    mean = torch.tensor(resize.image_mean).view(3, 1, 1)
    std = torch.tensor(resize.image_std).view(3, 1, 1)
    rgb = (shown * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    ax.imshow(rgb)
    masks = targets[0]["masks"].numpy()
    if len(masks):
        overlay = np.zeros((*masks.shape[1:], 4))
        overlay[masks.any(axis=0) > 0] = (1, 0.2, 0.2, 0.45)
        ax.imshow(overlay[: rgb.shape[0], : rgb.shape[1]])
    for x0, y0, x1, y1 in targets[0]["boxes"].tolist():
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="yellow", lw=1.5))
    h, w = batch.image_sizes[0]
    ax.set_title(f"train #{index}: model sees {w}x{h}, {len(masks)} damage areas", fontsize=10)
    ax.axis("off")
fig.suptitle("Zoom-out check: masks (red) and boxes (yellow) after zoom-out and Mask R-CNN's resize")
plt.tight_layout()
plt.savefig("zoom_check.png", dpi=80)
print("saved zoom_check.png")
