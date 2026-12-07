# One CarDD validation photo: the true damage outline, then what the pretrained and the
# from-scratch detectors draw. Shows what "mask AP" rewards: outlines that match.
import json, os
os.environ.setdefault("RUN_MODE", "last")
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from train_detector import find_split
from evaluate_detector import load_model

image_dir, ann = find_split("val")
coco = COCO(str(ann))
# A photo with one large, clear dent so the outlines are easy to see.
best = max((a for a in coco.anns.values() if a["category_id"] == 1 and not a.get("iscrowd")),
           key=lambda a: a["area"] if len(coco.imgToAnns[a["image_id"]]) == 1 else 0)
info = coco.imgs[best["image_id"]]
img = plt.imread(str(image_dir / info["file_name"]))
truth = coco.annToMask(best)
tensor = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255
device = torch.device("cpu")
panels = [("What a person outlined", truth, "#2F8F76")]
for run, label, color in [("last", "Pretrained model", "#2B6CC4"), ("scratch", "From-scratch model", "#C9741A")]:
    with torch.inference_mode():
        out = load_model(run, device)([tensor])[0]
    keep = out["scores"] >= 0.5
    mask = (out["masks"][keep, 0] > 0.5).any(0).numpy() if keep.any() else np.zeros_like(truth, bool)
    overlap = (mask & truth.astype(bool)).sum() / max((mask | truth.astype(bool)).sum(), 1)
    panels.append((f"{label}: {overlap:.0%} overlap", mask, color))
fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
for ax, (title, mask, color) in zip(axes, panels):
    ax.imshow(img); ax.axis("off")
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=4)
        ax.imshow(np.ma.masked_where(~mask.astype(bool), mask), alpha=0.35, cmap=matplotlib.colors.ListedColormap([color]))
    ax.set_title(title, fontsize=20, fontweight="bold", color="#1C2430", loc="left")
plt.tight_layout(); plt.savefig("outline_demo.png", dpi=110, facecolor="#F7F5F0")
print("saved", info["file_name"], [p[0] for p in panels])
