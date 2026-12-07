# Our chosen detector on two real GSA listings we labeled as damaged: what it outlines.
import csv, json, os
os.environ.setdefault("RUN_MODE", "last")
import numpy as np, torch, torchvision, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_detector import load_model, GSA_PHOTOS, MAX_SIDE_PX, DAMAGE_SCORE

labels = {r["photo_id"]: r["label"] for r in csv.DictReader(open("labels.csv"))}
ev = json.load(open("runs/evaluation.json"))["gsa"]
damaged = [p for p, l in labels.items() if l == "damage"]
caught = [p for p in damaged if p not in set(ev["missed"])]
print("caught damaged:", caught); print("gsa09 missed?", "gsa09" in ev["missed"], "gsa27 missed?", "gsa27" in ev["missed"])
picks = [("gsa09", "Nissan Frontier: buckled hood"), ("gsa27", "Chevrolet Malibu: crushed rear corner")]
model = load_model("last", torch.device("cpu"))
fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
for ax, (pid, title) in zip(axes, picks):
    img = torchvision.io.read_image(str(GSA_PHOTOS / f"{pid}.jpg"), torchvision.io.ImageReadMode.RGB)
    scale = MAX_SIDE_PX / max(img.shape[1:])
    if scale < 1:
        img = torchvision.transforms.functional.resize(img, [round(img.shape[1]*scale), round(img.shape[2]*scale)], antialias=True)
    with torch.inference_mode():
        out = model([img.float().div(255)])[0]
    keep = out["scores"] >= DAMAGE_SCORE
    ax.imshow(img.permute(1, 2, 0).numpy()); ax.axis("off")
    for m, s in zip(out["masks"][keep, 0], out["scores"][keep]):
        mask = (m > 0.5).numpy()
        ax.contour(mask.astype(float), levels=[0.5], colors=["#F0B45C"], linewidths=4)
        ax.imshow(np.ma.masked_where(~mask, mask), alpha=0.35, cmap=matplotlib.colors.ListedColormap(["#F0B45C"]))
    verdict = "CAUGHT: outlined the damage" if keep.any() else "MISSED: drew nothing"
    ax.set_title(f"{title}\n{verdict}", fontsize=19, fontweight="bold", loc="left",
                 color="#2F8F76" if keep.any() else "#B3261E")
plt.tight_layout(); plt.savefig("gsa_demo.png", dpi=100, facecolor="#F7F5F0")
print("saved")
