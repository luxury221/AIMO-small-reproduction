"""Offline CPU reconstruction of three fixed readouts from included cached matrices."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def verify_payload():
    manifest = read(HERE / "manifest.json")
    names = [row["path"] for row in manifest["files"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate package members.")
    for row in manifest["files"]:
        relative = row["path"]
        if not relative or "\\" in relative or any(part in ("", ".", "..") for part in relative.split("/")):
            raise ValueError("Unsafe package member.")
        path = (HERE / relative).resolve()
        if not path.is_relative_to(HERE) or not path.is_file():
            raise ValueError("Missing or escaped package member.")
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError("Package checksum mismatch: " + relative)
    return manifest


def arrays(matrix, kind):
    rows = matrix["rows"]
    if kind == "combined64":
        names = matrix["feature_names"]
        x = np.asarray([[row["features"][name] for name in names] for row in rows], dtype=np.float64)
        if any(type(row["is_robust"]) is not bool for row in rows):
            raise ValueError("Explicit boolean labels required.")
        y = np.asarray([int(row["is_robust"]) for row in rows])
        groups = None
    else:
        x = np.asarray([row["features"] for row in rows], dtype=np.float64)
        y = np.asarray([row["label"] for row in rows])
        groups = np.asarray([row["group"] for row in rows])
    expected = {"relation": (32, 4), "fallback": (31, 1), "combined64": (30, 3)}[kind]
    if x.shape != expected or not np.isfinite(x).all() or set(y.tolist()) != {0, 1}:
        raise ValueError("The complete finite fixed matrix and both classes are required.")
    return x, y, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New result directory; existing paths are refused.")
    args = parser.parse_args()
    started = time.perf_counter()
    manifest = verify_payload()
    actual_versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn")}
    if actual_versions != manifest["direct_package_versions"]:
        raise RuntimeError("Direct package versions differ from the tested environment; no fit was attempted.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # -I excludes project/PYTHONPATH imports; add only this already-verified source directory.
    sys.path.insert(0, str(HERE / "source"))
    from relation_fit import fit
    from fallback_fit import fit_weighted
    from template_free_training import fit_readout
    from template_free_readout import FEATURE_NAMES

    results = []
    for kind in ("relation", "fallback", "combined64"):
        matrix = read(HERE / "data" / (kind + ".json"))
        expected = read(HERE / "expected" / (kind + ".json"))
        x, y, groups = arrays(matrix, kind)
        write(output / (kind + "-fit-started.json"),
              {"started_utc": datetime.now(timezone.utc).isoformat(), "fit_count": 1, "parameter_search": False})
        if kind == "relation":
            mean, scale, theta = fit(x, y, groups, np.zeros(len(x)), 1.0)
            model = dict(mean=mean.tolist(), scale=scale.tolist(), weights=theta[1:].tolist(), bias=float(theta[0]))
        elif kind == "fallback":
            config = {"method": "logistic", "C": 1.0, "historical_weight": 0.0}
            scaler, estimator = fit_weighted(x, y, groups, np.zeros(len(x), dtype=bool), config)
            model = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                         weights=estimator.coef_.ravel().tolist(), bias=float(estimator.intercept_[0]))
        else:
            if matrix["feature_names"] != FEATURE_NAMES:
                raise ValueError("Fixed combined feature order required.")
            trained = fit_readout(matrix["rows"], list(FEATURE_NAMES), "combined")
            model = {name: trained[name] for name in ("mean", "scale", "weights", "bias")}
        comparison = x
        if kind == "combined64":
            records = read(HERE / "data/combined64-records43.json")
            if len(records) != 43 or len({row["pair_id"] for row in records}) != 43:
                raise ValueError("The complete43 diagnostic comparison is required.")
            comparison = np.asarray([[row["features"][name] for name in FEATURE_NAMES] for row in records], dtype=np.float64)
        if not np.isfinite(comparison).all():
            raise ValueError("Nonfinite comparison matrix.")
        old_logits = expected["bias"] + ((comparison - expected["mean"]) / expected["scale"]) @ np.asarray(expected["weights"])
        new_logits = model["bias"] + ((comparison - model["mean"]) / model["scale"]) @ np.asarray(model["weights"])
        errors = {name: float(np.max(np.abs(np.asarray(model[name]) - expected[name])))
                  for name in ("mean", "scale", "weights", "bias")}
        errors["logit"] = float(np.max(np.abs(old_logits - new_logits)))
        # The fallback deployment negates its agreement classifier; parity holds before and after that fixed operation.
        old_decisions, new_decisions = old_logits >= 0.0, new_logits >= 0.0
        if kind == "fallback":
            old_decisions, new_decisions = ~old_decisions, ~new_decisions
        same = bool(np.array_equal(old_decisions, new_decisions))
        limits = manifest["verification_limits"]
        passed = (max(errors["mean"], errors["scale"]) <= limits["scaler_max_abs_error"]
                  and max(errors["weights"], errors["bias"]) <= limits["coefficient_max_abs_error"]
                  and errors["logit"] <= limits["logit_max_abs_error"] and same)
        result = {"method": kind, "training_rows": len(x), "comparison_rows": len(comparison),
                  "fit_count": 1, "status": "PASS" if passed else "FAIL", "max_error": errors,
                  "all_decisions_identical": same, "model": model,
                  "independent_generalization_established": False}
        write(output / (kind + "-result.json"), result)
        results.append(result)
    summary = {"schema": "portable-cached-readout-reconstruction-result-v1",
               "completed_utc": datetime.now(timezone.utc).isoformat(),
               "status": "PASS" if all(row["status"] == "PASS" for row in results) else "FAIL",
               "fits": 3, "parameter_search": False, "methods": results,
               "environment": dict(python=platform.python_version(), **actual_versions),
               "elapsed_seconds_excluding_initial_numpy_import": time.perf_counter() - started,
               "manifest_sha256": sha(HERE / "manifest.json"), "model_calls": 0, "gpu_jobs": 0,
               "network_requests": 0, "candidate_changed": False,
               "full_historical_training_reproduction": False, "independent_generalization_established": False,
               "publication_status": "LOCAL_ONLY_PENDING_LICENSE_AND_AUTHOR_REVIEW"}
    write(output / "result.json", summary)
    print(json.dumps({"status": summary["status"], "fits": 3,
                      "method_status": {row["method"]: row["status"] for row in results}}))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
