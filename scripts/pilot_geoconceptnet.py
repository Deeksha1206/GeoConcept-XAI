import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch
from scripts import preprocess_eurosat
from geoconcept_xai.models.geoconceptnet import GeoConceptNet, GeoConceptNetConfig

config = json.loads(Path("configs/geoconceptnet_training.json").read_text(encoding="utf-8-sig"))
model_doc = json.loads(Path(config["model_config_path"]).read_text(encoding="utf-8-sig"))
model_config = GeoConceptNetConfig.from_dict(model_doc["architecture"])

rows, metadata, manifest_hash, metadata_hash = preprocess_eurosat.load_verified_manifest()
norm = json.loads(preprocess_eurosat.OUTPUT_PATH.read_text(encoding="utf-8-sig"))
batch_size = int(config["training"]["batch_size"])

train_rows = [r for r in rows if r["split_name"] == "train"]
images_np, labels_np, paths = next(preprocess_eurosat.iter_normalized_batches(
    train_rows, "train", norm, batch_size=batch_size
))

torch.set_num_threads(int(config["cpu_threads"]))
torch.manual_seed(int(config["seed"]))
model = GeoConceptNet(model_config)
images = torch.from_numpy(images_np)
labels = torch.from_numpy(labels_np)

start = time.perf_counter()
model.train()
output = model(images)
loss = torch.nn.functional.cross_entropy(output.logits, labels)
loss.backward()
elapsed = time.perf_counter() - start

print("PILOT: PASS")
print("Images:", tuple(images.shape), images.dtype)
print("Labels:", tuple(labels.shape), labels.dtype)
print("Samples:", len(paths))
print("Logits:", tuple(output.logits.shape))
print("Loss:", float(loss.detach()))
print("Backward pass: PASS")
print("Elapsed seconds:", round(elapsed, 2))
print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
