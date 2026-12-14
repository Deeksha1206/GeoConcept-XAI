import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import json
import time
import torch
from pathlib import Path
from scripts import preprocess_eurosat
from geoconcept_xai.models.geoconceptnet import GeoConceptNet, GeoConceptNetConfig

torch.set_num_threads(4)
torch.manual_seed(20261214)

cfg = json.loads(Path("configs/geoconceptnet_training.json").read_text(encoding="utf-8-sig"))
doc = json.loads(Path(cfg["model_config_path"]).read_text(encoding="utf-8-sig"))
model = GeoConceptNet(GeoConceptNetConfig.from_dict(doc["architecture"]))
model.train()

rows, _, _, _ = preprocess_eurosat.load_verified_manifest()
norm = json.loads(preprocess_eurosat.OUTPUT_PATH.read_text(encoding="utf-8-sig"))
train_rows = [r for r in rows if r["split_name"] == "train"]

for size in (8, 16, 32):
    print(f"\nBatch size {size}", flush=True)
    iterator = preprocess_eurosat.iter_normalized_batches(
        train_rows, "train", norm, batch_size=size
    )
    images_np, labels_np, _ = next(iterator)
    images = torch.from_numpy(images_np)
    labels = torch.from_numpy(labels_np)

    # Warm-up
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(images).logits, labels)
        loss.backward()

    timings = []
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        start = time.perf_counter()
        loss = torch.nn.functional.cross_entropy(model(images).logits, labels)
        loss.backward()
        timings.append(time.perf_counter() - start)

    average = sum(timings) / len(timings)
    print("Times:", [round(x, 2) for x in timings])
    print("Average:", round(average, 2), "seconds")
    print("Throughput:", round(size / average, 2), "samples/sec", flush=True)

print("\nBENCHMARK COMPLETE")