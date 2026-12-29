"""Train Isolation Forest on normal historical data, export ONNX + trees.json + reference scores."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
import skl2onnx
import sklearn
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import IsolationForest
from sklearn.ensemble._iforest import _average_path_length

FEATURE_NAMES = ["z_cpu", "z_mem", "z_lat", "is_error"]
ERROR_STATUS_THRESHOLD = 400


def compute_baselines(table) -> dict[tuple[str, str], tuple[int, np.ndarray, np.ndarray]]:
    """Compute (count, mean, std) for normal rows only (is_anomaly == 0)."""
    nodes = table["node_id"].to_pylist()
    services = table["service_id"].to_pylist()
    cpu = table["cpu_usage"].to_numpy()
    mem = table["mem_usage"].to_numpy()
    lat = table["latency_ms"].to_numpy()
    is_anom = table["is_anomaly"].to_numpy()

    keys = [f"{n}|{s}" for n, s in zip(nodes, services)]
    unique_keys, inverse = np.unique(keys, return_inverse=True)

    normal_mask = is_anom == 0
    inv_n = inverse[normal_mask]
    cpu_n = cpu[normal_mask]
    mem_n = mem[normal_mask]
    lat_n = lat[normal_mask]

    n_k = len(unique_keys)
    counts = np.bincount(inv_n, minlength=n_k).astype(np.int64)
    safe_counts = np.maximum(counts, 1)

    mean_cpu = np.bincount(inv_n, weights=cpu_n, minlength=n_k) / safe_counts
    mean_mem = np.bincount(inv_n, weights=mem_n, minlength=n_k) / safe_counts
    mean_lat = np.bincount(inv_n, weights=lat_n, minlength=n_k) / safe_counts

    d_cpu = cpu_n - mean_cpu[inv_n]
    d_mem = mem_n - mean_mem[inv_n]
    d_lat = lat_n - mean_lat[inv_n]

    m2_cpu = np.bincount(inv_n, weights=d_cpu * d_cpu, minlength=n_k)
    m2_mem = np.bincount(inv_n, weights=d_mem * d_mem, minlength=n_k)
    m2_lat = np.bincount(inv_n, weights=d_lat * d_lat, minlength=n_k)

    denom = np.maximum(counts - 1, 1)
    std_cpu = np.where(counts > 1, np.sqrt(np.maximum(m2_cpu / denom, 0.0)), 0.0)
    std_mem = np.where(counts > 1, np.sqrt(np.maximum(m2_mem / denom, 0.0)), 0.0)
    std_lat = np.where(counts > 1, np.sqrt(np.maximum(m2_lat / denom, 0.0)), 0.0)

    return {
        "keys": unique_keys.tolist(),
        "key_to_id": {k: i for i, k in enumerate(unique_keys.tolist())},
        "counts": counts,
        "mean": np.stack([mean_cpu, mean_mem, mean_lat], axis=1),
        "std": np.stack([std_cpu, std_mem, std_lat], axis=1),
    }


def transform_features(table, baselines: dict) -> tuple[np.ndarray, np.ndarray]:
    nodes = table["node_id"].to_pylist()
    services = table["service_id"].to_pylist()
    cpu = table["cpu_usage"].to_numpy()
    mem = table["mem_usage"].to_numpy()
    lat = table["latency_ms"].to_numpy()
    status = table["status_code"].to_numpy()
    is_anom = table["is_anomaly"].to_numpy()

    key_to_id = baselines["key_to_id"]
    key_ids = np.array([key_to_id[f"{n}|{s}"] for n, s in zip(nodes, services)], dtype=np.int32)

    means = baselines["mean"][key_ids]
    stds = baselines["std"][key_ids]

    raw = np.stack([cpu, mem, lat], axis=1)
    z = np.where(stds > 0.0, (raw - means) / np.where(stds > 0.0, stds, 1.0), 0.0)
    is_err = (status >= ERROR_STATUS_THRESHOLD).astype(np.float64).reshape(-1, 1)

    features = np.concatenate([z, is_err], axis=1).astype(np.float32)
    return features, is_anom


def export_trees(model: IsolationForest, out_path: Path, n_estimators: int, max_samples: int, seed: int):
    trees = []
    for est in model.estimators_:
        t = est.tree_
        trees.append({
            "node_count": int(t.node_count),
            "children_left": t.children_left.astype(int).tolist(),
            "children_right": t.children_right.astype(int).tolist(),
            "feature": t.feature.astype(int).tolist(),
            "threshold": [float(x) for x in t.threshold],
            "n_node_samples": t.n_node_samples.astype(int).tolist(),
        })

    c_max = float(_average_path_length(np.array([model.max_samples_]))[0])
    payload = {
        "n_estimators": int(n_estimators),
        "max_samples": int(model.max_samples_),
        "offset": float(model.offset_),
        "avg_path_length_max_samples": c_max,
        "n_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "error_status_threshold": ERROR_STATUS_THRESHOLD,
        "random_state": int(seed),
        "sklearn_version": sklearn.__version__,
        "skl2onnx_version": skl2onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "trees": trees,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Train IsolationForest and export ONNX + trees.json")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--contamination", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-sample", type=int, default=200_000)
    parser.add_argument("--ref-rows", type=int, default=5_000)
    args = parser.parse_args()

    args.models_dir.mkdir(parents=True, exist_ok=True)
    hist_table = pq.read_table(args.data_dir / "historical.parquet")
    stream_table = pq.read_table(args.data_dir / "stream.parquet")

    baselines = compute_baselines(hist_table)
    X_hist, y_hist = transform_features(hist_table, baselines)
    X_normal = X_hist[y_hist == 0]

    rng = np.random.default_rng(args.seed)
    if args.train_sample > 0 and X_normal.shape[0] > args.train_sample:
        idx = rng.choice(X_normal.shape[0], size=args.train_sample, replace=False)
        X_train = X_normal[idx]
    else:
        X_train = X_normal

    model = IsolationForest(
        n_estimators=args.n_estimators,
        max_samples=args.max_samples,
        contamination=args.contamination,
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(X_train)

    # Export ONNX model
    onnx_path = args.models_dir / "anomaly_model.onnx"
    initial_type = [("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))]
    target_opset = {"": 17, "ai.onnx.ml": 3}
    onx = convert_sklearn(model, initial_types=initial_type, target_opset=target_opset)
    onnx.checker.check_model(onx)
    onnx_path.write_bytes(onx.SerializeToString())

    # Export tree structure and offset
    trees_path = args.models_dir / "trees.json"
    export_trees(model, trees_path, args.n_estimators, args.max_samples, args.seed)

    # Compute reference scores on a deterministic slice of stream events (including anomalies & normal)
    X_stream, y_stream = transform_features(stream_table, baselines)
    n_ref = min(args.ref_rows, X_stream.shape[0])
    anom_idx = np.flatnonzero(y_stream == 1)
    norm_idx = np.flatnonzero(y_stream == 0)
    n_ref_anom = min(len(anom_idx), n_ref // 2)
    n_ref_norm = n_ref - n_ref_anom
    ref_idx = np.concatenate([
        rng.choice(anom_idx, size=n_ref_anom, replace=False),
        rng.choice(norm_idx, size=n_ref_norm, replace=False),
    ])
    ref_idx.sort()
    X_ref = X_stream[ref_idx]
    y_ref = y_stream[ref_idx]

    sklearn_decision = model.decision_function(X_ref)
    sklearn_label = model.predict(X_ref)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: X_ref})
    onnx_label = outputs[0].reshape(-1)
    onnx_score = outputs[1].reshape(-1)

    max_diff_sk_onnx = float(np.max(np.abs(sklearn_decision - onnx_score)))
    label_mismatches = int(np.sum(sklearn_label != onnx_label))

    # Full stream quick summary (for sanity reporting)
    all_decision = model.decision_function(X_stream)
    all_pred_anom = all_decision < 0.0
    tp = int(np.sum(all_pred_anom & (y_stream == 1)))
    fp = int(np.sum(all_pred_anom & (y_stream == 0)))
    fn = int(np.sum((~all_pred_anom) & (y_stream == 1)))

    # Inject 3 synthetic edge-case rows (zero z, exact-zero error, huge spike)
    edge_rows = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [10.0, 8.0, 12.0, 1.0],
    ], dtype=np.float32)
    edge_sk = model.decision_function(edge_rows)
    edge_ort = sess.run(None, {input_name: edge_rows})[1].reshape(-1)

    rows = []
    for i in range(X_ref.shape[0]):
        rows.append({
            "stream_index": int(ref_idx[i]),
            "features": [float(v) for v in X_ref[i]],
            "is_anomaly_gt": int(y_ref[i]),
            "sklearn_decision": float(sklearn_decision[i]),
            "sklearn_label": int(sklearn_label[i]),
            "onnx_score": float(onnx_score[i]),
            "onnx_label": int(onnx_label[i]),
        })
    for j in range(edge_rows.shape[0]):
        rows.append({
            "stream_index": -(j + 1),
            "features": [float(v) for v in edge_rows[j]],
            "is_anomaly_gt": -1,
            "sklearn_decision": float(edge_sk[j]),
            "sklearn_label": int(-1 if edge_sk[j] < 0 else 1),
            "onnx_score": float(edge_ort[j]),
            "onnx_label": int(-1 if edge_ort[j] < 0 else 1),
        })

    ref_path = args.models_dir / "python_reference_scores.json"
    ref_path.write_text(json.dumps({
        "n_rows": len(rows),
        "onnx_input_name": input_name,
        "onnx_output_names": [o.name for o in sess.get_outputs()],
        "max_abs_diff_sklearn_vs_onnx_py": max_diff_sk_onnx,
        "label_mismatches_sklearn_vs_onnx_py": label_mismatches,
        "rows": rows,
    }), encoding="utf-8")

    summary = {
        "train_rows_normal": int(X_train.shape[0]),
        "n_estimators": int(args.n_estimators),
        "max_samples": int(model.max_samples_),
        "offset": float(model.offset_),
        "onnx_bytes": onnx_path.stat().st_size,
        "trees_bytes": trees_path.stat().st_size,
        "onnx_input_name": input_name,
        "onnx_output_names": [o.name for o in sess.get_outputs()],
        "ref_rows": len(rows),
        "max_abs_diff_sklearn_vs_onnx_py": max_diff_sk_onnx,
        "label_mismatches_sklearn_vs_onnx_py": label_mismatches,
        "stream_eval_with_clean_baseline": {
            "total": int(X_stream.shape[0]),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        },
        "versions": {
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "skl2onnx": skl2onnx.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
