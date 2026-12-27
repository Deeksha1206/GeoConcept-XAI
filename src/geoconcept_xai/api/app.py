
"""FastAPI application for GeoConcept-XAI."""

import os
import sqlite3
from pathlib import Path

from fastapi import File, Form, UploadFile, HTTPException, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from geoconcept_xai.evidence.store import (
    get_calibration_results,
    get_geographic_results,
    get_run_artifacts,
    get_run_overview,
    get_run_metrics,
    get_uncertainty_results,
    get_evidence_graph,
)
app = FastAPI(
    title="GeoConcept-XAI API",
    description="Geographic reliability, uncertainty, calibration, and evidence services.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_PATH = os.getenv(
    "GEOCONCEPT_XAI_DB",
    str(PROJECT_ROOT / "data" / "geoconcept_xai.db"),
)


@app.get("/", tags=["Health"])
def root():
    return {
        "project": "GeoConcept-XAI",
        "status": "running",
        "message": "GeoConcept-XAI API is ready",
    }


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
    }


@app.get("/runs/{run_id}", tags=["Run Overview"])
def run_overview(run_id: str, database_path: str = Query(default=DATABASE_PATH)):
    try:
        run = get_run_overview(database_path, run_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return run


@app.get("/geographic/{run_id}", tags=["Geographic Reliability"])
def geographic_reliability(
    run_id: str,
    database_path: str = Query(default=DATABASE_PATH),
):
    """Return saved geographic reliability results for an experiment run."""
    try:
        if get_run_overview(database_path, run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        results = get_geographic_results(database_path, run_id)
    except (ValueError, OSError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return {
        "run_id": run_id,
        "database": database_path,
        "component_count": len(results),
        "results": results,
    }
@app.get("/calibration/{run_id}", tags=["Calibration"])
def calibration_summary(run_id: str, database_path: str = Query(default=DATABASE_PATH)):
    try:
        if get_run_overview(database_path, run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return {"run_id": run_id, "results": get_calibration_results(database_path, run_id)}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/uncertainty/{run_id}", tags=["Predictive Uncertainty"])
def uncertainty_summary(run_id: str, database_path: str = Query(default=DATABASE_PATH)):
    try:
        if get_run_overview(database_path, run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return {"run_id": run_id, "results": get_uncertainty_results(database_path, run_id)}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/evidence/{run_id}", tags=["Evidence and Provenance"])
def evidence_summary(run_id: str, database_path: str = Query(default=DATABASE_PATH)):
    try:
        run = get_run_overview(database_path, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return {"run_id": run_id, "run": run, "artifacts": get_run_artifacts(database_path, run_id)}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/metrics/{run_id}", tags=["Model Evaluation Metrics"])
def model_evaluation_metrics(
    run_id: str,
    database_path: str = Query(default=DATABASE_PATH),
):
    """Return saved model evaluation metrics for an experiment run."""
    try:
        if get_run_overview(database_path, run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        metrics = get_run_metrics(database_path, run_id)
    except (ValueError, OSError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return {
        "run_id": run_id,
        "database": database_path,
        "metric_count": len(metrics),
        "metrics": metrics,
    }

# GeoConceptNet live TIFF inference


@app.post("/concept-discovery/tile-fingerprint", tags=["Concept Discovery"])
async def concept_discovery_tile_fingerprint(file: UploadFile = File(...)):
    """Return an exploratory single-tile spectral and learned-activation signature.

    This endpoint deliberately does not claim dataset-level clustering, CAV/TCAV,
    prototypes, or geographic stability. It uses the same checkpoint and
    normalization path as /predict and preserves the provenance warning.
    """
    import io
    import json
    import numpy as np
    import tifffile
    import torch
    from geoconcept_xai.models.geoconceptnet import load_geoconceptnet_checkpoint

    if not file.filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(status_code=400, detail="Upload a TIFF file.")
    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="TIFF must be 20 MB or smaller.")
    try:
        array = tifffile.imread(io.BytesIO(raw))
        if array.shape != (64, 64, 13):
            raise ValueError(f"Expected TIFF shape (64, 64, 13), got {array.shape}")
        norm_path = PROJECT_ROOT / "data/processed/preprocessing/normalization.json"
        checkpoint_path = PROJECT_ROOT / "reports/geoconceptnet/run_seed_20261214_attempt3/best_checkpoint.pt"
        if not norm_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError("Normalization file or GeoConceptNet checkpoint is missing.")
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        stats = norm["normalization"]["fit_statistics"]
        means = np.array([x["mean"] for x in stats], dtype=np.float32)[:, None, None]
        stds = np.array([x["population_std"] for x in stats], dtype=np.float32)[:, None, None]
        normalized = ((array.astype(np.float32).transpose(2, 0, 1) - means) / stds).copy()
        tensor = torch.from_numpy(normalized).unsqueeze(0)
        model, checkpoint = load_geoconceptnet_checkpoint(checkpoint_path)
        with torch.no_grad():
            output = model(tensor, return_features=True)
        classes = norm["input"]["label_encoding"]["classes_in_index_order"]
        probabilities = output.probabilities[0].detach().cpu().numpy().astype(float)
        index = int(np.argmax(probabilities))
        band_names = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
        spectral = {name: {"mean": float(array[:, :, i].mean()), "std": float(array[:, :, i].std()),
                           "min": float(array[:, :, i].min()), "max": float(array[:, :, i].max())}
                    for i, name in enumerate(band_names)}
        learned = {}
        for name, value in output.features.items():
            x = value.detach().float().cpu()
            learned[name] = {"shape": list(x.shape[1:]), "mean": float(x.mean()),
                             "std": float(x.std(unbiased=False)), "min": float(x.min()), "max": float(x.max())}
        # Build a true-colour RGB preview from Sentinel-2 B04 (red), B03 (green), B02 (blue).
        # Percentile stretching is for display only; it does not alter model input or measurements.
        import base64
        import io as _io
        from PIL import Image
        rgb_bands = [array[:, :, 3], array[:, :, 2], array[:, :, 1]]
        rgb_channels = []
        for band in rgb_bands:
            low, high = np.percentile(band.astype(np.float32), [2, 98])
            if not np.isfinite(high - low) or high <= low:
                channel = np.zeros((64, 64), dtype=np.uint8)
            else:
                channel = np.clip((band.astype(np.float32) - low) / (high - low), 0, 1)
                channel = (channel * 255).astype(np.uint8)
            rgb_channels.append(channel)
        rgb = np.stack(rgb_channels, axis=-1)
        preview_buffer = _io.BytesIO()
        Image.fromarray(rgb, mode="RGB").resize((384, 384), Image.Resampling.NEAREST).save(preview_buffer, format="PNG")
        preview_data_uri = "data:image/png;base64," + base64.b64encode(preview_buffer.getvalue()).decode("ascii")
        return {
            "status": "exploratory_single_tile_fingerprint", "filename": file.filename,
            "preview_data_uri": preview_data_uri,
            "preview_description": "True-colour display preview using Sentinel-2 B04/B03/B02 with 2nd–98th percentile display stretch.",
            "predicted_class": classes[index], "confidence": float(probabilities[index]),
            "probabilities": {name: float(value) for name, value in zip(classes, probabilities)},
            "spectral": {"bands": spectral}, "learned_features": learned,
            "checkpoint_epoch": checkpoint.get("epoch"),
            "provenance_status": "UNRESOLVED",
            "scope_note": "Single-tile signature only; not dataset-level concept clustering, prototype selection, CAV/TCAV, or geographic stability.",
            "warning": "Exploratory result only. Checkpoint and current split/normalization provenance are unresolved; do not present as validated research evidence."
        }
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Tile fingerprint extraction failed: {exc}") from exc


@app.post("/predict")
async def predict_tiff(file: UploadFile = File(...)):
    import io
    import json
    import numpy as np
    import tifffile
    import torch
    from geoconcept_xai.models.geoconceptnet import load_geoconceptnet_checkpoint

    if not file.filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(status_code=400, detail="Upload a TIFF file.")

    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="TIFF must be 20 MB or smaller.")

    try:
        array = tifffile.imread(io.BytesIO(raw))
        if array.shape != (64, 64, 13):
            raise ValueError(f"Expected TIFF shape (64, 64, 13), got {array.shape}")

        norm_path = PROJECT_ROOT / "data/processed/preprocessing/normalization.json"
        checkpoint_path = PROJECT_ROOT / "reports/geoconceptnet/run_seed_20261214_attempt3/best_checkpoint.pt"
        if not norm_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError("Normalization file or GeoConceptNet checkpoint is missing.")

        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        stats = norm["normalization"]["fit_statistics"]
        means = np.array([x["mean"] for x in stats], dtype=np.float32)[:, None, None]
        stds = np.array([x["population_std"] for x in stats], dtype=np.float32)[:, None, None]
        tensor = torch.from_numpy(((array.astype(np.float32).transpose(2, 0, 1) - means) / stds).copy()).unsqueeze(0)

        model, checkpoint = load_geoconceptnet_checkpoint(checkpoint_path)
        with torch.no_grad():
            output = model(tensor, return_features=True)

        classes = norm["input"]["label_encoding"]["classes_in_index_order"]
        probs = output.probabilities[0].tolist()
        idx = int(np.argmax(probs))
        return {
            "status": "smoke_test_only",
            "filename": file.filename,
            "predicted_class": classes[idx],
            "confidence": probs[idx],
            "probabilities": dict(zip(classes, probs)),
            "feature_shapes": {k: list(v.shape) for k, v in output.features.items()},
            "checkpoint_epoch": checkpoint.get("epoch"),
            "warning": "Single-image inference only; not an independently validated research result."
        }
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.get("/evidence-graph/{run_id}", tags=["Evidence and Provenance"])
def evidence_graph(run_id: str, database_path: str = Query(default=DATABASE_PATH)):
    """Return persisted evidence-graph nodes and relationships."""
    try:
        graph = get_evidence_graph(database_path, run_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    if not graph["nodes"]:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return graph



@app.post("/explain", tags=["Explainability"])
async def explain_tiff(file: UploadFile = File(...), method: str = Form(default="integrated_gradients")):
    """Generate a single-tile exploratory attribution using the GeoConceptNet checkpoint.

    This is a smoke-test explanation, not a dataset-level validated XAI result.
    """
    import io
    import json
    import numpy as np
    import torch
    import tifffile
    from geoconcept_xai.models.geoconceptnet import load_geoconceptnet_checkpoint

    if method not in {"integrated_gradients", "gradcam", "lime", "shap"}:
        raise HTTPException(status_code=422, detail="Supported methods: integrated_gradients, gradcam, lime, shap.")
    if not file.filename or not file.filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(status_code=400, detail="Upload a TIFF file.")
    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="TIFF must be 20 MB or smaller.")
    try:
        image = tifffile.imread(io.BytesIO(raw))
        if image.shape != (64, 64, 13):
            raise ValueError(f"Expected TIFF shape (64, 64, 13), got {image.shape}")
        norm_path = PROJECT_ROOT / "data/processed/preprocessing/normalization.json"
        checkpoint_path = PROJECT_ROOT / "reports/geoconceptnet/run_seed_20261214_attempt3/best_checkpoint.pt"
        if not norm_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError("Normalization file or GeoConceptNet checkpoint is missing.")
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        stats = norm["normalization"]["fit_statistics"]
        means = np.asarray([x["mean"] for x in stats], dtype=np.float32)[:, None, None]
        stds = np.asarray([max(float(x["population_std"]), 1e-8) for x in stats], dtype=np.float32)[:, None, None]
        x = torch.from_numpy(((image.astype(np.float32).transpose(2, 0, 1) - means) / stds).copy()).unsqueeze(0)
        model, checkpoint = load_geoconceptnet_checkpoint(checkpoint_path)
        model.eval()
        with torch.no_grad():
            pred = model(x)
            class_idx = int(pred.logits.argmax(dim=1).item())
        if method == "integrated_gradients":
            from captum.attr import IntegratedGradients
            def forward(t):
                return model(t).logits
            attr, delta = IntegratedGradients(forward).attribute(
                x, baselines=torch.zeros_like(x), target=class_idx, n_steps=24,
                return_convergence_delta=True
            )
            scores = attr.detach().abs().mean(dim=(0, 2, 3)).cpu().numpy()
            attribution = attr.detach().sum(dim=1)[0].cpu().numpy()
            extra = {"convergence_delta": float(delta.detach().abs().mean().cpu())}
        elif method == "lime":
            from geoconcept_xai.explainability.lime_explainer import GeoConceptLIME
            explainer = GeoConceptLIME(model, num_samples=300)
            _, local_map, segments, _ = explainer.generate(x, class_idx=class_idx)
            attribution = np.asarray(local_map, dtype=np.float32)
            scores = np.zeros(13, dtype=np.float32)
            extra = {"lime_segments": int(np.max(segments) + 1), "lime_num_samples": 300,
                     "attribution_kind": "local_superpixel_mask",
                     "band_importance_note": "LIME reports spatial superpixel effects, not per-band scores."}
        elif method == "shap":
            import shap
            background = torch.zeros((1, *x.shape[1:]), dtype=x.dtype, device=x.device)
            class SelectedLogit(torch.nn.Module):
                def __init__(self, base, target):
                    super().__init__()
                    self.base, self.target = base, target
                def forward(self, inputs):
                    return self.base(inputs).logits[:, self.target:self.target + 1]
            selected_model = SelectedLogit(model, class_idx).eval()
            explainer = shap.GradientExplainer(selected_model, background)
            shap_values = explainer.shap_values(x, nsamples=64)
            values = np.asarray(shap_values).squeeze()
            if values.shape != tuple(x.shape[1:]):
                raise ValueError(f"Unexpected SHAP attribution shape {values.shape}; expected {tuple(x.shape[1:])}")
            attribution = values.sum(axis=0)
            scores = np.mean(np.abs(values), axis=(1, 2))
            extra = {"shap_background": "single_zero_normalized_reference", "shap_nsamples": 64,
                     "background_limitation": "SHAP uses one zero-valued normalized reference, not empirical background samples. Treat this as baseline-relative exploratory attribution."}
        else:
            from geoconcept_xai.explainability.gradcam import GeoConceptGradCAM
            explainer = GeoConceptGradCAM(model)
            try:
                cam, _ = explainer.generate(x, class_idx=class_idx)
                attribution = cam[0, 0].cpu().numpy()
            finally:
                explainer.remove_hooks()
            scores = np.zeros(13, dtype=np.float32)
            extra = {}
        classes = norm["input"]["label_encoding"]["classes_in_index_order"]
        return {
            "status": "exploratory_smoke_test_only", "method": method,
            "filename": file.filename, "predicted_class": classes[class_idx],
            "class_index": class_idx, "confidence": float(pred.probabilities[0, class_idx].item()),
            "attribution_map": np.asarray(attribution, dtype=float).tolist(),
            "band_importance": {f"B{i+1:02d}": float(v) for i, v in enumerate(scores)},
            "checkpoint_epoch": checkpoint.get("epoch"),
            "warning": "Single-tile exploratory attribution. Checkpoint/data provenance is unresolved; do not report as validated research evidence.",
            **extra,
        }
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Explanation failed: {exc}") from exc

@app.post("/counterfactual", tags=["Counterfactual Explanations"])
async def generate_counterfactual(
    file: UploadFile = File(...),
    target_class: str = Form(default=""),
    steps: int = Form(default=50),
):
    """Generate a bounded, input-space counterfactual for one multispectral tile.

    This is an exploratory model-space intervention, not a physically validated
    satellite observation or a dataset-level research result.
    """
    import io
    import json
    import numpy as np
    import torch
    import torch.nn.functional as F
    import tifffile
    from geoconcept_xai.models.geoconceptnet import load_geoconceptnet_checkpoint

    if not file.filename or not file.filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(status_code=400, detail="Upload a TIFF file.")
    if steps < 20 or steps > 100:
        raise HTTPException(status_code=422, detail="steps must be between 20 and 100.")
    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="TIFF must be 20 MB or smaller.")

    try:
        image = tifffile.imread(io.BytesIO(raw))
        if image.shape != (64, 64, 13):
            raise ValueError(f"Expected TIFF shape (64, 64, 13), got {image.shape}")

        norm_path = PROJECT_ROOT / "data/processed/preprocessing/normalization.json"
        checkpoint_path = PROJECT_ROOT / "reports/geoconceptnet/run_seed_20261214_attempt3/best_checkpoint.pt"
        if not norm_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError("Normalization file or GeoConceptNet checkpoint is missing.")

        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        stats = norm["normalization"]["fit_statistics"]
        means = np.asarray([v["mean"] for v in stats], dtype=np.float32)[:, None, None]
        stds = np.asarray([max(float(v["population_std"]), 1e-8) for v in stats], dtype=np.float32)[:, None, None]
        x = torch.from_numpy(((image.astype(np.float32).transpose(2, 0, 1) - means) / stds).copy()).unsqueeze(0)
        classes = norm["input"]["label_encoding"]["classes_in_index_order"]
        if len(classes) != 10:
            raise ValueError(f"Expected 10 class labels in normalization metadata, got {len(classes)}.")

        model, checkpoint = load_geoconceptnet_checkpoint(checkpoint_path)
        model.eval()
        with torch.no_grad():
            original = model(x)
            original_logits = original.logits.detach()
            original_probs = torch.softmax(original_logits, dim=1)[0]
            original_idx = int(original_logits.argmax(dim=1).item())

        if target_class.strip():
            if target_class not in classes:
                raise ValueError(f"Unknown target_class '{target_class}'. Choose one of: {', '.join(classes)}")
            target_idx = classes.index(target_class)
        else:
            ranked = torch.argsort(original_probs, descending=True)
            target_idx = int(ranked[1].item())

        if target_idx == original_idx:
            ranked = torch.argsort(original_probs, descending=True)
            target_idx = int(ranked[1].item())

        # Optimize only the input delta; freeze model weights while retaining
        # gradients through the model to the multispectral input.
        original_requires_grad = [p.requires_grad for p in model.parameters()]
        for p in model.parameters():
            p.requires_grad_(False)
        delta = torch.zeros_like(x, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=0.035)
        best_x = x.detach().clone()
        best_target_prob = float(original_probs[target_idx].item())
        steps_run = 0
        try:
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                candidate = x + delta
                logits = model(candidate).logits
                target_loss = F.cross_entropy(logits, torch.tensor([target_idx], dtype=torch.long))
                distance_penalty = torch.mean(delta.square())
                loss = target_loss + 0.04 * distance_penalty
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    delta.clamp_(-1.0, 1.0)
                    candidate = x + delta
                    probabilities = torch.softmax(model(candidate).logits, dim=1)[0]
                    target_prob = float(probabilities[target_idx].item())
                    if target_prob > best_target_prob:
                        best_target_prob = target_prob
                        best_x = candidate.detach().clone()
                    steps_run = step + 1
                    if int(probabilities.argmax().item()) == target_idx:
                        best_x = candidate.detach().clone()
                        break
        finally:
            for parameter, requires_grad in zip(model.parameters(), original_requires_grad):
                parameter.requires_grad_(requires_grad)

        with torch.no_grad():
            final_output = model(best_x)
            final_probs = torch.softmax(final_output.logits, dim=1)[0]
            final_idx = int(final_output.logits.argmax(dim=1).item())
        difference = (best_x - x).detach()[0].abs()
        mean_abs = float(difference.mean().item())
        rmse = float(torch.sqrt(torch.mean((best_x - x).square())).item())
        changed_fraction = float((difference > 1e-3).float().mean().item())
        band_change = difference.mean(dim=(1, 2)).cpu().numpy()
        change_map = difference.mean(dim=0).cpu().numpy()
        achieved = final_idx == target_idx

        return {
            "status": "exploratory_counterfactual",
            "filename": file.filename,
            "original_prediction": classes[original_idx],
            "original_confidence": float(original_probs[original_idx].item()),
            "counterfactual_prediction": classes[final_idx],
            "counterfactual_confidence": float(final_probs[final_idx].item()),
            "target_class": classes[target_idx],
            "target_achieved": bool(achieved),
            "original_probabilities": {name: float(value) for name, value in zip(classes, original_probs.cpu().tolist())},
            "counterfactual_probabilities": {name: float(value) for name, value in zip(classes, final_probs.cpu().tolist())},
            "mean_absolute_change": mean_abs,
            "rmse_change": rmse,
            "changed_fraction": changed_fraction,
            "steps_run": steps_run,
            "band_change": {f"B{i+1:02d}": float(v) for i, v in enumerate(band_change)},
            "change_map": change_map.astype(float).tolist(),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "perturbation_constraint": "Each normalized input channel is bounded to +/-1 training standard deviation from the original tile.",
            "warning": "Exploratory input-space counterfactual only. Modified values are not guaranteed to be physically realizable Sentinel-2 measurements; checkpoint/data provenance is unresolved. Do not present as validated scientific evidence.",
        }
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Counterfactual generation failed: {exc}") from exc

@app.post("/concept-band-previews")
async def concept_band_previews(file: UploadFile = File(...)):
    import base64
    import io
    import numpy as np
    import tifffile
    from PIL import Image

    try:
        raw = await file.read()
        cube = np.asarray(tifffile.imread(io.BytesIO(raw)))

        if cube.ndim != 3:
            raise HTTPException(400, detail=f"Invalid TIFF shape: {cube.shape}")

        if cube.shape[-1] == 13:
            pass
        elif cube.shape[0] == 13:
            cube = np.moveaxis(cube, 0, -1)
        else:
            raise HTTPException(400, detail=f"Expected 13 bands, got {cube.shape}")

        cube = cube.astype(np.float32)
        names = ["B01","B02","B03","B04","B05","B06","B07",
                 "B08","B8A","B09","B10","B11","B12"]

        def stretch(channel):
            lo, hi = np.percentile(channel[np.isfinite(channel)], [2, 98])
            if hi <= lo:
                hi = lo + 1
            arr = np.clip((np.nan_to_num(channel, nan=lo)-lo)/(hi-lo), 0, 1)
            return (arr*255).astype(np.uint8), float(lo), float(hi)

        def encode(image):
            image = Image.fromarray(image)
            image = image.resize((256,256), Image.Resampling.NEAREST)
            stream = io.BytesIO()
            image.save(stream, format="PNG")
            return base64.b64encode(stream.getvalue()).decode()

        def rgb(channels):
            return encode(np.stack([stretch(c)[0] for c in channels], axis=-1))

        composites = {
            "true_color": {
                "png_base64": rgb([cube[...,3],cube[...,2],cube[...,1]]),
                "description": "Natural colour: B04/B03/B02."
            },
            "false_color": {
                "png_base64": rgb([cube[...,7],cube[...,3],cube[...,2]]),
                "description": "Near-infrared false colour: vegetation often appears red."
            },
            "swir": {
                "png_base64": rgb([cube[...,12],cube[...,7],cube[...,3]]),
                "description": "SWIR/NIR composite: B12/B08/B04."
            }
        }

        ndvi = (cube[...,7]-cube[...,3])/(cube[...,7]+cube[...,3]+1e-8)
        t = (np.clip(ndvi,-1,1)+1)/2
        colors = np.stack([
            np.interp(t,[0,.5,1],[110,230,20]),
            np.interp(t,[0,.5,1],[65,220,120]),
            np.interp(t,[0,.5,1],[35,120,55])
        ],axis=-1).astype(np.uint8)

        composites["ndvi"] = {
            "png_base64": encode(colors),
            "description": "NDVI derived from B08 and B04."
        }

        bands = []
        for i,name in enumerate(names):
            arr,lo,hi = stretch(cube[...,i])
            bands.append({
                "name":name,
                "png_base64":encode(arr),
                "display_min":round(lo,5),
                "display_max":round(hi,5)
            })

        return {
            "width":int(cube.shape[1]),
            "height":int(cube.shape[0]),
            "bands":bands,
            "composites":composites
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, detail=str(exc)) from exc