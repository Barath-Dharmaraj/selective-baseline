"""Phase 2: Empirical evaluation and correctness check of the safe-range test.

Measures minimum split-threshold margin `m`, skip rate across batch sizes,
tree counts, and correction magnitudes, and verifies ZERO mismatches against
full replay (including sequential multi-step repairs and edge cases).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from sklearn.ensemble._iforest import _average_path_length

ERROR_STATUS_THRESHOLD = 400
N_CONT_FEATURES = 3  # cpu, mem, latency


@dataclass
class KeyStats:
    n: int
    mean: np.ndarray  # shape (3,), float64
    m2: np.ndarray    # shape (3,), float64

    def copy(self) -> "KeyStats":
        return KeyStats(self.n, self.mean.copy(), self.m2.copy())

    def std(self) -> np.ndarray:
        if self.n < 2:
            return np.zeros(N_CONT_FEATURES, dtype=np.float64)
        return np.sqrt(np.maximum(self.m2 / (self.n - 1), 0.0))

    def admit_batch(self, raw: np.ndarray) -> None:
        nb = raw.shape[0]
        if nb == 0:
            return
        mean_b = raw.mean(axis=0)
        d = raw - mean_b
        m2_b = np.sum(d * d, axis=0)
        if self.n == 0:
            self.n = nb
            self.mean = mean_b
            self.m2 = m2_b
            return
        n_new = self.n + nb
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (nb / n_new)
        self.m2 = self.m2 + m2_b + (delta * delta) * (self.n * nb / n_new)
        self.n = n_new

    def remove_subset(self, raw_b: np.ndarray) -> None:
        nb = raw_b.shape[0]
        if nb == 0:
            return
        na = self.n
        nr = na - nb
        if nr <= 0:
            self.n = 0
            self.mean = np.zeros(N_CONT_FEATURES, dtype=np.float64)
            self.m2 = np.zeros(N_CONT_FEATURES, dtype=np.float64)
            return
        mean_b = raw_b.mean(axis=0)
        d_b = raw_b - mean_b
        m2_b = np.sum(d_b * d_b, axis=0)
        mean_r = (na * self.mean - nb * mean_b) / nr
        delta = mean_b - mean_r
        m2_r = self.m2 - m2_b - (delta * delta) * (nr * nb / na)
        if nr < 2:
            m2_r = np.zeros(N_CONT_FEATURES, dtype=np.float64)
        else:
            m2_r = np.maximum(m2_r, 0.0)
        self.n = nr
        self.mean = mean_r
        self.m2 = m2_r


def compute_features(raw: np.ndarray, is_err: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    safe_std = np.where(stds > 0.0, stds, 1.0)
    z = np.where(stds > 0.0, (raw - means) / safe_std, 0.0)
    feats = np.empty((raw.shape[0], 4), dtype=np.float32)
    feats[:, :3] = z.astype(np.float32)
    feats[:, 3] = is_err
    return feats


def extract_flat_trees(model: IsolationForest) -> tuple[list[dict], float, float]:
    trees = []
    for est in model.estimators_:
        t = est.tree_
        trees.append({
            "left": t.children_left.astype(np.int32),
            "right": t.children_right.astype(np.int32),
            "feat": t.feature.astype(np.int32),
            "thresh": t.threshold.astype(np.float64),
            "n_samples": t.n_node_samples.astype(np.int32),
        })
    c_max = float(_average_path_length(np.array([model.max_samples_]))[0])
    return trees, float(model.offset_), c_max


def build_c_table(max_samples: int) -> np.ndarray:
    return _average_path_length(np.arange(max_samples + 1, dtype=np.float64))


def score_rows_with_per_row_margins(
    feats: np.ndarray,
    trees: list[dict],
    offset: float,
    c_max: float,
    c_table: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score float32 rows in batch and return (scores, flags, row_m[n_rows, 3])."""
    n_rows = feats.shape[0]
    n_trees = len(trees)
    total_depth = np.zeros(n_rows, dtype=np.float64)
    row_m = np.full((n_rows, N_CONT_FEATURES), np.inf, dtype=np.float64)

    for tr in trees:
        left = tr["left"]
        right = tr["right"]
        feat = tr["feat"]
        thresh = tr["thresh"]
        n_samp = tr["n_samples"]

        nodes = np.zeros(n_rows, dtype=np.int32)
        depth = np.zeros(n_rows, dtype=np.float64)
        active = np.arange(n_rows, dtype=np.int32)

        while active.size > 0:
            cur_nodes = nodes[active]
            is_internal = left[cur_nodes] != -1
            if not np.all(is_internal):
                leaf_rows = active[~is_internal]
                depth[leaf_rows] += c_table[n_samp[nodes[leaf_rows]]]
                active = active[is_internal]
                if active.size == 0:
                    break
                cur_nodes = nodes[active]

            f_idx = feat[cur_nodes]
            t_val = thresh[cur_nodes]
            vals = feats[active, f_idx].astype(np.float64)

            cont = f_idx < N_CONT_FEATURES
            if np.any(cont):
                c_rows = active[cont]
                c_feat = f_idx[cont]
                c_dist = np.abs(vals[cont] - t_val[cont])
                np.minimum.at(row_m, (c_rows, c_feat), c_dist)

            go_left = vals <= t_val
            nodes[active] = np.where(go_left, left[cur_nodes], right[cur_nodes])
            depth[active] += 1.0

        total_depth += depth

    mean_depth = total_depth / n_trees
    score_samples = -np.power(2.0, -mean_depth / c_max)
    scores = score_samples - offset
    flags = scores < 0.0
    return scores, flags, row_m


def is_safe_range(
    m_vec: np.ndarray,
    z_vec: np.ndarray,
    mean_old: np.ndarray,
    std_old: np.ndarray,
    mean_new: np.ndarray,
    std_new: np.ndarray,
) -> bool:
    for j in range(N_CONT_FEATURES):
        s_old = float(std_old[j])
        s_new = float(std_new[j])
        m_old = float(mean_old[j])
        m_new = float(mean_new[j])
        mj = float(m_vec[j])
        zj = float(z_vec[j])

        # Treat zero/non-positive variance explicitly: always rescore.
        if s_old <= 0.0 or s_new <= 0.0:
            return False

        # If no tree split on feature j for this (batch, key) slice, it cannot affect splits.
        if math.isinf(mj):
            continue

        if mj <= 0.0:
            return False

        lhs = abs(m_new - m_old) + zj * abs(s_new - s_old)
        z_upper = max(1.0, zj + min(mj, 1e6))
        guard = 2e-6 * z_upper * s_new + 1e-9 * max(1.0, abs(m_old), abs(m_new), s_old, s_new)
        if not ((lhs + guard) < (mj * s_new)):
            return False
    return True


def build_initial_baselines(hist_table) -> tuple[dict[str, int], list[KeyStats]]:
    nodes = hist_table["node_id"].to_pylist()
    services = hist_table["service_id"].to_pylist()
    cpu = hist_table["cpu_usage"].to_numpy()
    mem = hist_table["mem_usage"].to_numpy()
    lat = hist_table["latency_ms"].to_numpy()
    is_anom = hist_table["is_anomaly"].to_numpy()

    keys = [f"{n}|{s}" for n, s in zip(nodes, services)]
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    key_to_id = {k: i for i, k in enumerate(unique_keys.tolist())}
    n_k = len(unique_keys)

    normal = is_anom == 0
    inv_n = inverse[normal]
    raw_n = np.stack([cpu[normal], mem[normal], lat[normal]], axis=1)

    counts = np.bincount(inv_n, minlength=n_k).astype(np.int64)
    safe_c = np.maximum(counts, 1)
    means = np.empty((n_k, 3), dtype=np.float64)
    m2s = np.empty((n_k, 3), dtype=np.float64)
    for j in range(3):
        means[:, j] = np.bincount(inv_n, weights=raw_n[:, j], minlength=n_k) / safe_c
        d = raw_n[:, j] - means[inv_n, j]
        m2s[:, j] = np.bincount(inv_n, weights=d * d, minlength=n_k)

    stats = [KeyStats(int(counts[k]), means[k].copy(), m2s[k].copy()) for k in range(n_k)]
    return key_to_id, stats


def run_config(
    batch_size: int,
    n_trees: int,
    repair_mode: str,
    stream_data: dict,
    base_baselines: list[KeyStats],
    trees: list[dict],
    offset: float,
    c_max: float,
    c_table: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    total_rows = (stream_data["n_rows"] // batch_size) * batch_size
    n_batches = total_rows // batch_size
    n_keys = len(base_baselines)

    raw_all = stream_data["raw"][:total_rows]
    err_all = stream_data["is_err"][:total_rows]
    key_all = stream_data["key_ids"][:total_rows]
    batch_ids = np.arange(total_rows, dtype=np.int32) // batch_size

    # Group row indices by (batch_id, key_id) via single sort
    pair_ids = batch_ids * n_keys + key_all
    order = np.argsort(pair_ids, kind="stable")
    sorted_pairs = pair_ids[order]
    uniq_pairs, starts, counts = np.unique(sorted_pairs, return_index=True, return_counts=True)

    # Initial pass: score batch-by-batch with live baseline admission of non-flagged events
    current_baselines = [ks.copy() for ks in base_baselines]
    cur_mean = np.array([ks.mean for ks in current_baselines], dtype=np.float64)
    cur_std = np.array([ks.std() for ks in current_baselines], dtype=np.float64)

    last_scores = np.empty(total_rows, dtype=np.float64)
    last_flags = np.empty(total_rows, dtype=bool)
    last_mean_used = np.empty((total_rows, 3), dtype=np.float64)
    last_std_used = np.empty((total_rows, 3), dtype=np.float64)
    last_row_m = np.empty((total_rows, 3), dtype=np.float64)
    admitted_mask = np.zeros(total_rows, dtype=bool)

    for b in range(n_batches):
        s = b * batch_size
        e = s + batch_size
        bk = key_all[s:e]
        br = raw_all[s:e]
        be = err_all[s:e]
        bm = cur_mean[bk]
        bs = cur_std[bk]
        feats = compute_features(br, be, bm, bs)
        sc, fl, rm = score_rows_with_per_row_margins(feats, trees, offset, c_max, c_table)
        last_scores[s:e] = sc
        last_flags[s:e] = fl
        last_mean_used[s:e] = bm
        last_std_used[s:e] = bs
        last_row_m[s:e] = rm

        adm = ~fl
        admitted_mask[s:e] = adm
        if np.any(adm):
            adm_k = bk[adm]
            adm_r = br[adm]
            for k in np.unique(adm_k):
                k_int = int(k)
                current_baselines[k_int].admit_batch(adm_r[adm_k == k_int])
                cur_mean[k_int] = current_baselines[k_int].mean
                cur_std[k_int] = current_baselines[k_int].std()

    # Aggregate per-(batch, key) margin records
    n_pairs = uniq_pairs.size
    pair_batch = uniq_pairs // n_keys
    pair_key = uniq_pairs % n_keys
    pair_m = np.empty((n_pairs, 3), dtype=np.float64)
    pair_z = np.empty((n_pairs, 3), dtype=np.float64)
    pair_mean_used = np.empty((n_pairs, 3), dtype=np.float64)
    pair_std_used = np.empty((n_pairs, 3), dtype=np.float64)

    for i in range(n_pairs):
        rows = order[starts[i] : starts[i] + counts[i]]
        pair_m[i] = last_row_m[rows].min(axis=0)
        mu = last_mean_used[rows[0]]
        sd = last_std_used[rows[0]]
        pair_mean_used[i] = mu
        pair_std_used[i] = sd
        safe_sd = np.where(sd > 0.0, sd, 1.0)
        z_f32 = np.where(sd > 0.0, (raw_all[rows] - mu) / safe_sd, 0.0).astype(np.float32)
        pair_z[i] = np.abs(z_f32.astype(np.float64)).max(axis=0)

    # Record m distribution before repair
    finite_m = pair_m[np.isfinite(pair_m)]
    if finite_m.size == 0:
        finite_m = np.array([0.0])

    # Build repair rounds
    conf_indices = stream_data["conf_indices"]
    in_range_conf = conf_indices[conf_indices < total_rows]
    adm_conf = in_range_conf[admitted_mask[in_range_conf]]
    if repair_mode == "realistic_1":
        pick = adm_conf[: min(100, adm_conf.size)]
        rounds = [pick] if pick.size > 0 else []
    elif repair_mode == "realistic_all":
        rounds = [adm_conf] if adm_conf.size > 0 else []
    elif repair_mode == "multi_step":
        rounds = [arr for arr in np.array_split(adm_conf, 5) if arr.size > 0] if adm_conf.size >= 5 else ([adm_conf] if adm_conf.size > 0 else [])
    elif repair_mode == "stress_large":
        chosen_keys = rng.choice(n_keys, size=10, replace=False)
        stress_idx = []
        for k in chosen_keys:
            k_adm = np.flatnonzero((key_all == k) & admitted_mask)
            if k_adm.size > 0:
                stress_idx.append(k_adm[: max(1, int(k_adm.size * 0.25))])
        rounds = [np.concatenate(stress_idx)] if stress_idx else []
    else:
        raise ValueError(f"Unknown repair_mode: {repair_mode}")

    total_pairs_checked = 0
    total_pairs_skipped = 0
    total_pairs_rescored = 0
    total_pairs_untouched = 0
    total_batches_checked = 0
    total_batches_fully_skipped = 0
    total_rows_possible = 0
    total_rows_rescored = 0
    total_rows_skipped_matching = 0
    total_flips = 0
    score_mismatches = 0
    flag_mismatches = 0

    ever_touched_keys: set[int] = set()
    for round_idx in rounds:
        touched_keys = set()
        for k in np.unique(key_all[round_idx]):
            k_int = int(k)
            current_baselines[k_int].remove_subset(raw_all[round_idx[key_all[round_idx] == k_int]])
            cur_mean[k_int] = current_baselines[k_int].mean
            cur_std[k_int] = current_baselines[k_int].std()
            touched_keys.add(k_int)
        ever_touched_keys.update(touched_keys)

        rescore_row_lists = []
        rescore_pair_idx = []
        batch_has_rescore = np.zeros(n_batches, dtype=bool)

        for i in range(n_pairs):
            k_int = int(pair_key[i])
            cnt = int(counts[i])
            total_rows_possible += cnt
            if k_int not in touched_keys:
                total_pairs_untouched += 1
                continue

            total_pairs_checked += 1
            if is_safe_range(
                pair_m[i], pair_z[i],
                pair_mean_used[i], pair_std_used[i],
                cur_mean[k_int], cur_std[k_int],
            ):
                total_pairs_skipped += 1
                total_rows_skipped_matching += cnt
            else:
                total_pairs_rescored += 1
                total_rows_rescored += cnt
                batch_has_rescore[pair_batch[i]] = True
                rescore_pair_idx.append(i)
                rescore_row_lists.append(order[starts[i] : starts[i] + cnt])

        total_batches_checked += n_batches
        total_batches_fully_skipped += int(np.sum(~batch_has_rescore))

        # Vectorized rescore of all non-safe rows
        if rescore_row_lists:
            r_rows = np.concatenate(rescore_row_lists)
            r_keys = key_all[r_rows]
            r_mu = cur_mean[r_keys]
            r_sd = cur_std[r_keys]
            r_feats = compute_features(raw_all[r_rows], err_all[r_rows], r_mu, r_sd)
            new_sc, new_fl, new_rm = score_rows_with_per_row_margins(r_feats, trees, offset, c_max, c_table)

            total_flips += int(np.sum(last_flags[r_rows] != new_fl))
            last_scores[r_rows] = new_sc
            last_flags[r_rows] = new_fl
            last_row_m[r_rows] = new_rm

            offset_pos = 0
            for idx_p in rescore_pair_idx:
                cnt = int(counts[idx_p])
                k_int = int(pair_key[idx_p])
                pair_m[idx_p] = new_rm[offset_pos : offset_pos + cnt].min(axis=0)
                pair_z[idx_p] = np.abs(r_feats[offset_pos : offset_pos + cnt, :3].astype(np.float64)).max(axis=0)
                pair_mean_used[idx_p] = cur_mean[k_int]
                pair_std_used[idx_p] = cur_std[k_int]
                offset_pos += cnt

        # EXACT invariant check:
        # 1) Every TOUCHED (batch, key) pair must match full replay using current_baselines[k].
        # 2) Every UNTOUCHED (batch, key) pair must still match full replay using its recorded scoring baseline.
        ref_mean = np.empty_like(raw_all)
        ref_std = np.empty_like(raw_all)
        for i in range(n_pairs):
            rows_i = order[starts[i] : starts[i] + counts[i]]
            k_int = int(pair_key[i])
            if k_int in ever_touched_keys:
                ref_mean[rows_i] = cur_mean[k_int]
                ref_std[rows_i] = cur_std[k_int]
            else:
                ref_mean[rows_i] = pair_mean_used[i]
                ref_std[rows_i] = pair_std_used[i]
        ref_feats = compute_features(raw_all, err_all, ref_mean, ref_std)
        ref_sc, ref_fl, _ = score_rows_with_per_row_margins(ref_feats, trees, offset, c_max, c_table)
        score_mismatches += int(np.sum(np.abs(last_scores - ref_sc) > 1e-12))
        flag_mismatches += int(np.sum(last_flags != ref_fl))

    touched_skip = (total_pairs_skipped / total_pairs_checked) if total_pairs_checked else 0.0
    match_row_skip = (
        total_rows_skipped_matching / (total_rows_skipped_matching + total_rows_rescored)
        if (total_rows_skipped_matching + total_rows_rescored)
        else 0.0
    )
    all_row_skip = 1.0 - (total_rows_rescored / total_rows_possible) if total_rows_possible else 0.0

    return {
        "batch_size": batch_size,
        "n_trees": n_trees,
        "repair_mode": repair_mode,
        "batches": n_batches,
        "rounds": len(rounds),
        "removed_events": int(sum(r.size for r in rounds)),
        "touched_pairs": total_pairs_checked,
        "touched_pairs_skipped": total_pairs_skipped,
        "touched_pairs_rescored": total_pairs_rescored,
        "untouched_pairs": total_pairs_untouched,
        "touched_skip_pct": round(touched_skip * 100.0, 2),
        "matching_row_skip_pct": round(match_row_skip * 100.0, 2),
        "overall_row_skip_pct": round(all_row_skip * 100.0, 2),
        "batches_fully_skipped_pct": round(
            (total_batches_fully_skipped / total_batches_checked * 100.0) if total_batches_checked else 0.0, 2
        ),
        "decision_flips": total_flips,
        "score_mismatches": score_mismatches,
        "flag_mismatches": flag_mismatches,
        "m_stats": {
            "count": int(finite_m.size),
            "p10": round(float(np.percentile(finite_m, 10)), 6),
            "p50": round(float(np.percentile(finite_m, 50)), 6),
            "p90": round(float(np.percentile(finite_m, 90)), 6),
            "frac_zero": round(float(np.mean(finite_m == 0.0)), 4),
            "frac_lt_1e-4": round(float(np.mean(finite_m < 1e-4)), 4),
            "frac_lt_1e-3": round(float(np.mean(finite_m < 1e-3)), 4),
            "frac_lt_1e-2": round(float(np.mean(finite_m < 1e-2)), 4),
        },
    }


def run_edge_case_property_test(trees: list[dict], offset: float, c_max: float, c_table: np.ndarray) -> dict:
    rng = np.random.default_rng(12345)
    mismatches = 0
    checks = 0
    safe_hits = 0

    for trial in range(50):
        n_init = int(rng.integers(2, 2000))
        mu_true = rng.uniform(20.0, 80.0, size=3)
        sd_true = rng.uniform(1.0, 10.0, size=3)
        if trial == 0:
            raw_init = rng.normal(mu_true, sd_true, size=(n_init, 3))
            raw_init[:, 0] = 50.0  # zero variance
        elif trial == 1:
            raw_init = rng.normal(mu_true, sd_true, size=(3, 3))  # force nR < 2
        else:
            raw_init = rng.normal(mu_true, sd_true, size=(n_init, 3))

        ks = KeyStats(0, np.zeros(3), np.zeros(3))
        ks.admit_batch(raw_init)

        b_size = int(rng.integers(1, 32))
        batch_raw = rng.normal(mu_true, sd_true, size=(b_size, 3))
        batch_err = (rng.random(b_size) < 0.05).astype(np.float32)

        if trial == 2:
            tr = trees[0]
            f0 = int(tr["feat"][0])
            if 0 <= f0 < 3:
                batch_raw[0, f0] = ks.mean[f0] + float(tr["thresh"][0]) * ks.std()[f0]

        mu_u = ks.mean.copy()
        sd_u = ks.std().copy()
        feats0 = compute_features(batch_raw, batch_err, np.tile(mu_u, (b_size, 1)), np.tile(sd_u, (b_size, 1)))
        s_cur, fl_cur, rm0 = score_rows_with_per_row_margins(feats0, trees, offset, c_max, c_table)
        m_cur = rm0.min(axis=0)
        z_cur = np.abs(feats0[:, :3].astype(np.float64)).max(axis=0)

        for step in range(5):
            if ks.n <= 2:
                break
            max_rem = 1 if step < 3 else max(1, min(ks.n - 1, 5))
            rem = raw_init[:max_rem]
            raw_init = raw_init[max_rem:]
            ks.remove_subset(rem)

            mu_n = ks.mean.copy()
            sd_n = ks.std().copy()
            if is_safe_range(m_cur, z_cur, mu_u, sd_u, mu_n, sd_n):
                safe_hits += 1
            else:
                fn = compute_features(batch_raw, batch_err, np.tile(mu_n, (b_size, 1)), np.tile(sd_n, (b_size, 1)))
                s_cur, fl_cur, rmn = score_rows_with_per_row_margins(fn, trees, offset, c_max, c_table)
                m_cur = rmn.min(axis=0)
                z_cur = np.abs(fn[:, :3].astype(np.float64)).max(axis=0)
                mu_u = mu_n
                sd_u = sd_n

            f_ref = compute_features(batch_raw, batch_err, np.tile(mu_n, (b_size, 1)), np.tile(sd_n, (b_size, 1)))
            s_ref, fl_ref, _ = score_rows_with_per_row_margins(f_ref, trees, offset, c_max, c_table)
            checks += 1
            if np.max(np.abs(s_cur - s_ref)) > 1e-12 or np.any(fl_cur != fl_ref):
                mismatches += 1

    return {"trials": 50, "checks": checks, "safe_skips": safe_hits, "mismatches": mismatches}


def main():
    parser = argparse.ArgumentParser(description="Phase 2 safe-range test experiment")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("models/safe_range_experiment.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retained-rows", type=int, default=32_768)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    hist_table = pq.read_table(args.data_dir / "historical.parquet")
    stream_table = pq.read_table(args.data_dir / "stream.parquet")

    key_to_id, base_baselines = build_initial_baselines(hist_table)

    s_nodes = stream_table["node_id"].to_pylist()
    s_svcs = stream_table["service_id"].to_pylist()
    key_ids = np.array([key_to_id[f"{n}|{s}"] for n, s in zip(s_nodes, s_svcs)], dtype=np.int32)
    raw = np.stack([
        stream_table["cpu_usage"].to_numpy(),
        stream_table["mem_usage"].to_numpy(),
        stream_table["latency_ms"].to_numpy(),
    ], axis=1)
    is_err = (stream_table["status_code"].to_numpy() >= ERROR_STATUS_THRESHOLD).astype(np.float32)

    conf_indices = []
    with (args.data_dir / "confirmations.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            conf_indices.append(json.loads(line)["event_index"])

    stream_data = {
        "n_rows": min(args.retained_rows, raw.shape[0]),
        "raw": raw,
        "is_err": is_err,
        "key_ids": key_ids,
        "conf_indices": np.array(sorted(set(conf_indices)), dtype=np.int32),
    }

    h_nodes = hist_table["node_id"].to_pylist()
    h_svcs = hist_table["service_id"].to_pylist()
    h_keys = np.array([key_to_id[f"{n}|{s}"] for n, s in zip(h_nodes, h_svcs)], dtype=np.int32)
    h_anom = hist_table["is_anomaly"].to_numpy()
    normal_idx = np.flatnonzero(h_anom == 0)
    train_idx = rng.choice(normal_idx, size=min(200_000, normal_idx.size), replace=False)

    h_raw = np.stack([
        hist_table["cpu_usage"].to_numpy()[train_idx],
        hist_table["mem_usage"].to_numpy()[train_idx],
        hist_table["latency_ms"].to_numpy()[train_idx],
    ], axis=1)
    h_err = (hist_table["status_code"].to_numpy()[train_idx] >= ERROR_STATUS_THRESHOLD).astype(np.float32)
    h_k = h_keys[train_idx]
    h_means = np.array([ks.mean for ks in base_baselines])
    h_stds = np.array([ks.std() for ks in base_baselines])
    X_train = compute_features(h_raw, h_err, h_means[h_k], h_stds[h_k])

    t_payload = json.loads((args.models_dir / "trees.json").read_text(encoding="utf-8"))
    exported_trees = [
        {
            "left": np.array(t["children_left"], dtype=np.int32),
            "right": np.array(t["children_right"], dtype=np.int32),
            "feat": np.array(t["feature"], dtype=np.int32),
            "thresh": np.array(t["threshold"], dtype=np.float64),
            "n_samples": np.array(t["n_node_samples"], dtype=np.int32),
        }
        for t in t_payload["trees"]
    ]
    exported_offset = float(t_payload["offset"])
    exported_c_max = float(t_payload["avg_path_length_max_samples"])
    c_table = build_c_table(int(t_payload["max_samples"]))

    edge_result = run_edge_case_property_test(exported_trees, exported_offset, exported_c_max, c_table)

    results = []
    for bsz in [64, 256, 1024, 4096]:
        for mode in ["realistic_1", "realistic_all", "multi_step", "stress_large"]:
            results.append(run_config(
                bsz, 100, mode, stream_data, base_baselines,
                exported_trees, exported_offset, exported_c_max, c_table, rng,
            ))

    for nt in [25, 50, 200]:
        clf = IsolationForest(
            n_estimators=nt, max_samples=256, contamination=0.01, random_state=args.seed, n_jobs=-1
        )
        clf.fit(X_train)
        trs, off, cmx = extract_flat_trees(clf)
        for mode in ["realistic_1", "realistic_all"]:
            results.append(run_config(
                256, nt, mode, stream_data, base_baselines,
                trs, off, cmx, c_table, rng,
            ))

    report = {
        "retained_rows": stream_data["n_rows"],
        "edge_case_property_test": edge_result,
        "experiments": results,
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("EDGE CASE PROPERTY TEST:", json.dumps(edge_result))
    print()
    header = f"{'bsz':>5} {'trees':>5} {'mode':>13} {'rem':>5} {'touch':>6} {'tSkip%':>7} {'mRowSk%':>8} {'allSk%':>7} {'p10(m)':>9} {'p50(m)':>9} {'m<1e-3':>7} {'flips':>5} {'mis':>4}"
    print(header)
    print("-" * len(header))
    for r in results:
        ms = r["m_stats"]
        mis = r["score_mismatches"] + r["flag_mismatches"]
        print(
            f"{r['batch_size']:5d} {r['n_trees']:5d} {r['repair_mode']:>13} "
            f"{r['removed_events']:5d} {r['touched_pairs']:6d} "
            f"{r['touched_skip_pct']:7.2f} {r['matching_row_skip_pct']:8.2f} {r['overall_row_skip_pct']:7.2f} "
            f"{ms['p10']:9.5f} {ms['p50']:9.5f} {ms['frac_lt_1e-3']:7.3f} "
            f"{r['decision_flips']:5d} {mis:4d}"
        )


if __name__ == "__main__":
    main()
