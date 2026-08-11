"""Shared helpers for compression-lineage AUC recovery experiments."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import REPO_ROOT, read_json


HDIMS_ROOT = Path(os.environ.get("HDIMS_ROOT", REPO_ROOT / "external" / "hdims"))
DEFAULT_LR_CALIBRATION = HDIMS_ROOT / "configs/lr_calibration.json"


def load_raw_split(cache_root: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    split_dir = cache_root / split
    emb_files = sorted(split_dir.glob("emb_[0-9][0-9][0-9][0-9].pt"))
    emb_tensors = []
    label_tensors = []
    for emb_path in emb_files:
        shard = emb_path.stem.split("_")[-1]
        emb_tensors.append(torch.load(emb_path, map_location="cpu").float())
        label_tensors.append(torch.load(split_dir / f"labels_{shard}.pt", map_location="cpu").long())
    emb = torch.cat(emb_tensors, dim=0).numpy().astype(np.float32, copy=False)
    labels = torch.cat(label_tensors, dim=0).numpy()
    return emb, labels


def load_lr_calibration(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = read_json(path)
    return payload.get("params", {})


def classifier_lr_params(
    dim: int,
    calibration: dict[str, dict[str, Any]],
    use_calibration: bool,
    backend: str,
    max_iter_override: int | None,
    tol_override: float | None,
    c_override: float | None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"solver": "lbfgs"} if backend == "sklearn" else {}
    source = f"{backend}_default"
    if use_calibration and str(dim) in calibration:
        cal = calibration[str(dim)]
        allowed_keys = ["C", "tol", "max_iter", "penalty"]
        if backend == "cuml":
            allowed_keys.append("linesearch_max_iter")
        for key in allowed_keys:
            if key in cal and cal[key] is not None:
                params[key] = cal[key]
        source = "hdims_lr_calibration"
    if max_iter_override is not None:
        params["max_iter"] = max_iter_override
        source = f"{source}+max_iter_override"
    if tol_override is not None:
        params["tol"] = tol_override
        source = f"{source}+tol_override"
    if c_override is not None:
        params["C"] = c_override
        source = f"{source}+c_override"
    return {"params": params, "source": source}


def as_numpy(array: Any) -> np.ndarray:
    try:
        import cupy as cp

        if isinstance(array, cp.ndarray):
            return cp.asnumpy(array)
    except Exception:
        pass
    return np.asarray(array)


def fit_predict_lr(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    representation: str,
    lr_params: dict[str, Any],
    backend: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    convergence_warning = False
    caught_messages: list[str] = []
    if backend == "cuml":
        import cupy as cp
        import cuml
        from cuml.preprocessing import StandardScaler as CumlStandardScaler

        train_x = cp.asarray(train_features)
        test_x = cp.asarray(test_features)
        train_y = cp.asarray(train_labels)
        scaler = CumlStandardScaler()
        train_scaled = scaler.fit_transform(train_x)
        test_scaled = scaler.transform(test_x)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf = cuml.LogisticRegression(**lr_params)
            clf.fit(train_scaled, train_y)
            for item in caught:
                msg = str(item.message)
                if "L-BFGS stopped" in msg or "line search failed" in msg or "convergence" in msg.lower():
                    convergence_warning = True
                    caught_messages.append(msg)
        pred = as_numpy(clf.predict(test_scaled))
        proba = as_numpy(clf.predict_proba(test_scaled))
        classes = np.unique(train_labels).astype(int)
    else:
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_features)
        test_scaled = scaler.transform(test_features)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf = LogisticRegression(**lr_params)
            clf.fit(train_scaled, train_labels)
            for item in caught:
                if issubclass(item.category, ConvergenceWarning):
                    convergence_warning = True
                    caught_messages.append(str(item.message))
        pred = clf.predict(test_scaled)
        proba = clf.predict_proba(test_scaled)
        classes = clf.classes_.astype(int)

    macro_auc = float(roc_auc_score(test_labels, proba, labels=classes, multi_class="ovr", average="macro"))
    weighted_auc = float(roc_auc_score(test_labels, proba, labels=classes, multi_class="ovr", average="weighted"))
    metrics = {
        "representation": representation,
        "macro_auc_ovr": macro_auc,
        "weighted_auc_ovr": weighted_auc,
        "accuracy": float(accuracy_score(test_labels, pred)),
        "precision_macro": float(precision_score(test_labels, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(test_labels, pred, average="macro", zero_division=0)),
        "convergence_warning": convergence_warning,
        "warning_count": len(caught_messages),
        "warning_messages": " | ".join(caught_messages[:3]),
    }

    per_class_rows: list[dict[str, Any]] = []
    for idx, class_id in enumerate(classes.tolist()):
        target = (test_labels == class_id).astype(np.int32)
        per_class_auc = None
        if target.min() != target.max():
            per_class_auc = float(roc_auc_score(target, proba[:, idx]))
        per_class_rows.append(
            {
                "representation": representation,
                "class_id": int(class_id),
                "class_auc_ovr": per_class_auc,
                "test_support": int(target.sum()),
            }
        )
    return metrics, per_class_rows


def lr_param_row(
    representation: str,
    dim: int,
    source: str,
    params: dict[str, Any],
    backend: str,
) -> dict[str, Any]:
    return {
        "representation": representation,
        "dim": dim,
        "source": source,
        "params_json": json.dumps(params, sort_keys=True),
        "dropped_cuml_only_params": "none" if backend == "cuml" else "linesearch_max_iter",
    }
