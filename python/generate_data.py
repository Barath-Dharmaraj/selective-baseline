"""Generate deterministic synthetic cloud telemetry (historical + replay stream + late confirmations)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


SCHEMA = pa.schema([
    ("timestamp", pa.int64()),
    ("node_id", pa.string()),
    ("service_id", pa.string()),
    ("cpu_usage", pa.float64()),
    ("mem_usage", pa.float64()),
    ("latency_ms", pa.float64()),
    ("status_code", pa.int32()),
    ("is_anomaly", pa.int8()),
])


def build_key_profiles(rng: np.random.Generator, n_nodes: int, n_services: int):
    nodes = [f"node-{i:03d}" for i in range(n_nodes)]
    services = [f"svc-{j:02d}" for j in range(n_services)]
    n_keys = n_nodes * n_services

    key_node = np.array([nodes[k // n_services] for k in range(n_keys)], dtype=object)
    key_svc = np.array([services[k % n_services] for k in range(n_keys)], dtype=object)

    cpu_mean = rng.uniform(22.0, 58.0, size=n_keys)
    cpu_std = rng.uniform(3.5, 9.0, size=n_keys)
    mem_mean = rng.uniform(30.0, 68.0, size=n_keys)
    mem_std = rng.uniform(3.0, 7.5, size=n_keys)
    lat_mean = rng.uniform(18.0, 140.0, size=n_keys)
    lat_std = rng.uniform(4.0, 22.0, size=n_keys)

    return {
        "n_keys": n_keys,
        "key_node": key_node,
        "key_svc": key_svc,
        "cpu_mean": cpu_mean,
        "cpu_std": cpu_std,
        "mem_mean": mem_mean,
        "mem_std": mem_std,
        "lat_mean": lat_mean,
        "lat_std": lat_std,
    }


def sample_status_codes(rng: np.random.Generator, n: int, error_prob: float | np.ndarray) -> np.ndarray:
    u = rng.random(n)
    codes = np.full(n, 200, dtype=np.int32)
    is_err = u < error_prob
    n_err = int(np.sum(is_err))
    if n_err > 0:
        err_choices = np.array([500, 502, 503, 504, 429, 404], dtype=np.int32)
        err_weights = np.array([0.35, 0.15, 0.20, 0.10, 0.12, 0.08])
        codes[is_err] = rng.choice(err_choices, size=n_err, p=err_weights)
    return codes


def generate_historical(
    rng: np.random.Generator,
    profiles: dict,
    n_rows: int,
    start_ts_ms: int,
    step_ms: int,
    out_path: Path,
    chunk_size: int = 250_000,
) -> dict:
    n_keys = profiles["n_keys"]
    writer = pq.ParquetWriter(out_path, SCHEMA, compression="snappy")
    ts = start_ts_ms
    total_anomalies = 0

    try:
        written = 0
        while written < n_rows:
            m = min(chunk_size, n_rows - written)
            key_ids = rng.integers(0, n_keys, size=m)
            timestamps = ts + np.arange(m, dtype=np.int64) * step_ms
            ts += m * step_ms

            cpu = rng.normal(profiles["cpu_mean"][key_ids], profiles["cpu_std"][key_ids])
            mem = rng.normal(profiles["mem_mean"][key_ids], profiles["mem_std"][key_ids])
            lat = rng.normal(profiles["lat_mean"][key_ids], profiles["lat_std"][key_ids])
            status = sample_status_codes(rng, m, 0.004)
            is_anom = np.zeros(m, dtype=np.int8)

            # Small fraction of labeled historical anomalies so training explicitly filters them out.
            anom_mask = rng.random(m) < 0.003
            n_anom = int(np.sum(anom_mask))
            if n_anom > 0:
                cpu[anom_mask] += rng.uniform(4.5, 8.0, size=n_anom) * profiles["cpu_std"][key_ids[anom_mask]]
                mem[anom_mask] += rng.uniform(3.0, 6.0, size=n_anom) * profiles["mem_std"][key_ids[anom_mask]]
                lat[anom_mask] += rng.uniform(5.0, 10.0, size=n_anom) * profiles["lat_std"][key_ids[anom_mask]]
                status[anom_mask] = sample_status_codes(rng, n_anom, 0.55)
                is_anom[anom_mask] = 1
                total_anomalies += n_anom

            table = pa.table(
                {
                    "timestamp": pa.array(timestamps, type=pa.int64()),
                    "node_id": pa.array(profiles["key_node"][key_ids], type=pa.string()),
                    "service_id": pa.array(profiles["key_svc"][key_ids], type=pa.string()),
                    "cpu_usage": pa.array(np.clip(cpu, 0.0, 100.0), type=pa.float64()),
                    "mem_usage": pa.array(np.clip(mem, 0.0, 100.0), type=pa.float64()),
                    "latency_ms": pa.array(np.clip(lat, 0.5, 5000.0), type=pa.float64()),
                    "status_code": pa.array(status, type=pa.int32()),
                    "is_anomaly": pa.array(is_anom, type=pa.int8()),
                },
                schema=SCHEMA,
            )
            writer.write_table(table)
            written += m
    finally:
        writer.close()

    return {
        "rows": n_rows,
        "anomalies": total_anomalies,
        "normal_rows": n_rows - total_anomalies,
        "end_ts_ms": ts,
    }


def generate_stream(
    rng: np.random.Generator,
    profiles: dict,
    n_rows: int,
    start_ts_ms: int,
    step_ms: int,
    stream_out: Path,
    confirm_out: Path,
) -> dict:
    n_keys = profiles["n_keys"]
    key_ids = rng.integers(0, n_keys, size=n_rows)
    timestamps = start_ts_ms + np.arange(n_rows, dtype=np.int64) * step_ms

    cpu = rng.normal(profiles["cpu_mean"][key_ids], profiles["cpu_std"][key_ids])
    mem = rng.normal(profiles["mem_mean"][key_ids], profiles["mem_std"][key_ids])
    lat = rng.normal(profiles["lat_mean"][key_ids], profiles["lat_std"][key_ids])
    status = sample_status_codes(rng, n_rows, 0.004)
    is_anom = np.zeros(n_rows, dtype=np.int8)
    scenario = np.zeros(n_rows, dtype=np.int8)  # 0=normal, 1=spike, 2=drift, 3=contaminating

    # 1. Sudden spikes across random keys (clearly anomalous)
    spike_mask = rng.random(n_rows) < 0.012
    n_spike = int(np.sum(spike_mask))
    if n_spike > 0:
        sk = key_ids[spike_mask]
        cpu[spike_mask] += rng.uniform(4.5, 9.0, size=n_spike) * profiles["cpu_std"][sk]
        mem[spike_mask] += rng.uniform(3.0, 6.5, size=n_spike) * profiles["mem_std"][sk]
        lat[spike_mask] += rng.uniform(5.0, 11.0, size=n_spike) * profiles["lat_std"][sk]
        status[spike_mask] = sample_status_codes(rng, n_spike, 0.65)
        is_anom[spike_mask] = 1
        scenario[spike_mask] = 1

    # 2. Slow drift on 12 dedicated keys during middle of stream
    drift_keys = rng.choice(n_keys, size=min(12, n_keys), replace=False)
    drift_start = int(n_rows * 0.15)
    drift_end = int(n_rows * 0.85)
    drift_span = max(1, drift_end - drift_start)
    in_drift_window = (np.arange(n_rows) >= drift_start) & (np.arange(n_rows) < drift_end)
    drift_mask = in_drift_window & np.isin(key_ids, drift_keys) & (scenario == 0)
    drift_idx = np.flatnonzero(drift_mask)
    if drift_idx.size > 0:
        progress = (drift_idx - drift_start) / drift_span  # 0.0 -> 1.0
        dk = key_ids[drift_idx]
        cpu[drift_idx] += (0.5 + 3.8 * progress) * profiles["cpu_std"][dk]
        mem[drift_idx] += (0.4 + 2.8 * progress) * profiles["mem_std"][dk]
        lat[drift_idx] += (0.6 + 4.2 * progress) * profiles["lat_std"][dk]
        # Label as anomaly once drift exceeds mild warm-up
        anom_drift = progress >= 0.25
        is_anom[drift_idx[anom_drift]] = 1
        scenario[drift_idx[anom_drift]] = 2

    # 3. Contaminating moderate anomalies on 24 dedicated keys (likely to evade initial scoring)
    remaining_keys = np.setdiff1d(np.arange(n_keys), drift_keys)
    contam_keys = rng.choice(remaining_keys, size=min(24, remaining_keys.size), replace=False)
    contam_window = (np.arange(n_rows) >= int(n_rows * 0.05)) & (np.arange(n_rows) < int(n_rows * 0.90))
    contam_mask = contam_window & np.isin(key_ids, contam_keys) & (scenario == 0) & (rng.random(n_rows) < 0.28)
    contam_idx = np.flatnonzero(contam_mask)
    if contam_idx.size > 0:
        ck = key_ids[contam_idx]
        cpu[contam_idx] += rng.uniform(1.4, 2.7, size=contam_idx.size) * profiles["cpu_std"][ck]
        mem[contam_idx] += rng.uniform(1.0, 2.2, size=contam_idx.size) * profiles["mem_std"][ck]
        lat[contam_idx] += rng.uniform(1.5, 2.9, size=contam_idx.size) * profiles["lat_std"][ck]
        is_anom[contam_idx] = 1
        scenario[contam_idx] = 3

    cpu = np.clip(cpu, 0.0, 100.0)
    mem = np.clip(mem, 0.0, 100.0)
    lat = np.clip(lat, 0.5, 5000.0)

    table = pa.table(
        {
            "timestamp": pa.array(timestamps, type=pa.int64()),
            "node_id": pa.array(profiles["key_node"][key_ids], type=pa.string()),
            "service_id": pa.array(profiles["key_svc"][key_ids], type=pa.string()),
            "cpu_usage": pa.array(cpu, type=pa.float64()),
            "mem_usage": pa.array(mem, type=pa.float64()),
            "latency_ms": pa.array(lat, type=pa.float64()),
            "status_code": pa.array(status, type=pa.int32()),
            "is_anomaly": pa.array(is_anom, type=pa.int8()),
        },
        schema=SCHEMA,
    )
    pq.write_table(table, stream_out, compression="snappy")

    # 4. Generate delayed confirmations for anomalous events
    scenario_names = {1: "spike", 2: "drift", 3: "contaminating"}
    anom_indices = np.flatnonzero(is_anom == 1)
    # Confirm 85% of contaminating, 60% of drift, 40% of spikes with realistic delays
    confirm_records = []
    for idx in anom_indices:
        sc = int(scenario[idx])
        keep_prob = 0.85 if sc == 3 else (0.60 if sc == 2 else 0.40)
        if rng.random() > keep_prob:
            continue
        delay_events = int(rng.integers(500, 25_001))
        confirm_ts = int(timestamps[idx]) + delay_events * step_ms
        k = int(key_ids[idx])
        confirm_records.append({
            "event_index": int(idx),
            "event_timestamp": int(timestamps[idx]),
            "confirm_timestamp": confirm_ts,
            "delay_events": delay_events,
            "node_id": str(profiles["key_node"][k]),
            "service_id": str(profiles["key_svc"][k]),
            "cpu_usage": float(cpu[idx]),
            "mem_usage": float(mem[idx]),
            "latency_ms": float(lat[idx]),
            "status_code": int(status[idx]),
            "scenario": scenario_names[sc],
        })

    confirm_records.sort(key=lambda r: (r["confirm_timestamp"], r["event_index"]))
    with confirm_out.open("w", encoding="utf-8") as f:
        for rec in confirm_records:
            f.write(json.dumps(rec) + "\n")

    counts = {
        "spike": int(np.sum(scenario == 1)),
        "drift": int(np.sum(scenario == 2)),
        "contaminating": int(np.sum(scenario == 3)),
    }
    return {
        "rows": n_rows,
        "anomalies": int(np.sum(is_anom == 1)),
        "normal_rows": int(np.sum(is_anom == 0)),
        "scenarios": counts,
        "drift_keys": [f"{profiles['key_node'][k]}|{profiles['key_svc'][k]}" for k in sorted(drift_keys.tolist())],
        "contaminating_keys": [f"{profiles['key_node'][k]}|{profiles['key_svc'][k]}" for k in sorted(contam_keys.tolist())],
        "confirmations": len(confirm_records),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic cloud telemetry datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--historical-rows", type=int, default=1_000_000)
    parser.add_argument("--stream-rows", type=int, default=200_000)
    parser.add_argument("--nodes", type=int, default=50)
    parser.add_argument("--services", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    profiles = build_key_profiles(rng, args.nodes, args.services)

    start_ts_ms = 1_767_225_600_000  # 2026-01-01T00:00:00Z
    step_ms = 10

    hist_path = args.out_dir / "historical.parquet"
    stream_path = args.out_dir / "stream.parquet"
    confirm_path = args.out_dir / "confirmations.jsonl"
    manifest_path = args.out_dir / "data_manifest.json"

    hist_info = generate_historical(rng, profiles, args.historical_rows, start_ts_ms, step_ms, hist_path)
    stream_info = generate_stream(rng, profiles, args.stream_rows, hist_info["end_ts_ms"], step_ms, stream_path, confirm_path)

    manifest = {
        "seed": args.seed,
        "nodes": args.nodes,
        "services": args.services,
        "unique_keys": profiles["n_keys"],
        "schema": [f.name for f in SCHEMA],
        "historical": {**hist_info, "file": hist_path.name, "bytes": hist_path.stat().st_size},
        "stream": {**stream_info, "file": stream_path.name, "bytes": stream_path.stat().st_size},
        "confirmations_file": confirm_path.name,
        "confirmations_bytes": confirm_path.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
