# Time the chosen detector on the 400 GSA photos, same 1,024 px resize as the Qwen screener.
import json, os, statistics, time
os.environ.setdefault("RUN_MODE", "last")
import torch, torchvision
from evaluate_detector import load_model, GSA_PHOTOS, MAX_SIDE_PX

device = torch.device("cuda")
model = load_model("last", device)
photos = sorted(GSA_PHOTOS.glob("*.jpg"))
params = sum(p.numel() for p in model.parameters())

def prep(path):
    img = torchvision.io.read_image(str(path), torchvision.io.ImageReadMode.RGB)
    scale = MAX_SIDE_PX / max(img.shape[1:])
    if scale < 1:
        img = torchvision.transforms.functional.resize(img, [round(img.shape[1]*scale), round(img.shape[2]*scale)], antialias=True)
    return img.float().div(255).to(device)

with torch.inference_mode():
    for p in photos[:5]:
        model([prep(p)])  # warm-up, not timed
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    times = []
    for p in photos:
        img = prep(p); torch.cuda.synchronize(); t = time.perf_counter()
        model([img]); torch.cuda.synchronize(); times.append(time.perf_counter() - t)
out = {"gpu": torch.cuda.get_device_name(0), "photos": len(times), "parameters": params,
       "median_seconds": statistics.median(times), "total_seconds": sum(times),
       "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1024**3}
print(json.dumps(out, indent=2)); json.dump(out, open("runs/detector_timing.json", "w"), indent=2)
