import os
from time import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np
import pandas as pd
from tqdm import tqdm


####################################
# PFSP instance I/O and makespan
####################################
def read_instance(file_path):
    """
    Read a Taillard PFSP instance.
    Returns: (n_jobs, n_machines, processing_times)
    """
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    header = lines[0].split()
    if len(header) < 2:
        raise ValueError(f"Invalid instance header: {file_path}")
    n_jobs, n_machines = map(int, header[:2])

    processing_times = [[] for _ in range(n_jobs)]
    for j in range(n_jobs):
        times = list(map(int, lines[j + 1].split()))
        if len(times) != n_machines:
            raise ValueError(
                f"Job {j} has {len(times)} machines; expected {n_machines}"
            )
        for m in range(n_machines):
            processing_times[j].append((m, times[m]))

    return n_jobs, n_machines, processing_times


def calculate_makespan(schedule, op_data, n_machine):
    """
    Standard permutation flow shop makespan (naive DP).
    """
    n_jobs = len(schedule)
    completion = np.zeros((n_jobs + 1, n_machine + 1), dtype=np.int64)
    for i, job in enumerate(schedule, start=1):
        for m in range(1, n_machine + 1):
            pt = op_data[job][m - 1][1]
            completion[i, m] = max(completion[i - 1, m], completion[i, m - 1]) + pt
    return int(completion[n_jobs, n_machine])


####################################
# Statistics / similarity
####################################
def trimmed_mean(data, trim_ratio=0.3):
    """
    Trim both ends by trim_ratio and take mean.
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    if n == 0:
        return 0.0
    trim = int(n * trim_ratio)
    if 2 * trim >= n:
        return float(data.mean())
    sorted_data = np.sort(data)
    return float(sorted_data[trim : n - trim].mean())


def trimmed_std(data, trim_ratio=0.3):
    """
    Standard deviation within trimmed range.
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    if n == 0:
        return 0.0
    trim = int(n * trim_ratio)
    if 2 * trim >= n:
        return float(data.std())
    sorted_data = np.sort(data)
    return float(sorted_data[trim : n - trim].std())


def cosine_similarity(vec_a, vec_b):
    """
    Cosine similarity between two vectors.
    """
    vec_a = np.asarray(vec_a, dtype=float)
    vec_b = np.asarray(vec_b, dtype=float)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def jaccard_similarity(bin_a, bin_b):
    """
    Jaccard similarity for 0/1 (bool) vectors.
    """
    bin_a = np.asarray(bin_a, dtype=bool)
    bin_b = np.asarray(bin_b, dtype=bool)
    intersection = np.logical_and(bin_a, bin_b).sum()
    union = np.logical_or(bin_a, bin_b).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def to_binary_vector_trimmed_normality(vec, trimmed_mean_vec, trimmed_std_vec):
    """
    For each machine k:
      mean_k - std_k <= p_{j,k} <= mean_k + std_k  -> 1, else 0
    """
    vec = np.asarray(vec, dtype=float)
    trimmed_mean_vec = np.asarray(trimmed_mean_vec, dtype=float)
    trimmed_std_vec = np.asarray(trimmed_std_vec, dtype=float)
    lower = trimmed_mean_vec - trimmed_std_vec
    upper = trimmed_mean_vec + trimmed_std_vec
    is_normal = np.logical_and(vec >= lower, vec <= upper)
    return is_normal.astype(np.int32)


####################################
# CJH: cosine + jaccard heuristic with local window
####################################
def cjh_heuristic(
    op_data,
    n_machine,
    w1=0.1,
    w2=0.9,
    alpha=1.0,
    trim_ratio=0.1,
):
    """
    Cosine + Jaccard PFSP heuristic (local-window version).

    Initialization:
      - Compute baseline (trimmed mean) and normal ranges (trimmed std).
      - Score each job vs baseline using cosine + Jaccard.
      - Fix the candidate order by descending score.

    Insertion:
      - For each candidate, try all insertion positions.
      - Evaluate cost = makespan - alpha * local_window_similarity.
      - Choose the position with minimum cost.
    """
    if not (0.0 <= w1 <= 1.0):
        raise ValueError("w1 must be in [0, 1]")
    if not (0.0 <= w2 <= 1.0):
        raise ValueError("w2 must be in [0, 1]")

    # job j -> processing time vector per machine
    job_vectors = np.array([[op[1] for op in job] for job in op_data], dtype=np.float32)
    num_jobs = len(op_data)

    # baseline (trimmed mean) and trimmed std per machine
    trimmed_means = np.array(
        [trimmed_mean(job_vectors[:, m], trim_ratio=trim_ratio) for m in range(n_machine)]
    )
    trimmed_stds = np.array(
        [trimmed_std(job_vectors[:, m], trim_ratio=trim_ratio) for m in range(n_machine)]
    )

    # cosine similarity vs baseline
    init_cos = np.array(
        [cosine_similarity(job_vectors[j], trimmed_means) for j in range(num_jobs)]
    )

    # normality profile for each job
    job_normality_profiles = []
    for j in range(num_jobs):
        prof = to_binary_vector_trimmed_normality(
            job_vectors[j], trimmed_means, trimmed_stds
        )
        job_normality_profiles.append(prof)

    baseline_normality_profile = np.ones(n_machine, dtype=np.int32)

    # Jaccard vs baseline
    init_jac = np.array(
        [
            jaccard_similarity(job_normality_profiles[j], baseline_normality_profile)
            for j in range(num_jobs)
        ]
    )

    def local_window_similarity(sequence, pos, candidate_job):
        """
        If candidate_job is inserted at pos, compute local-window similarity.
        """
        if len(sequence) == 0:
            vec = job_vectors[candidate_job]
        else:
            if pos == 0:
                window_jobs = [candidate_job, sequence[0]]
            elif pos == len(sequence):
                window_jobs = [sequence[-1], candidate_job]
            else:
                window_jobs = [sequence[pos - 1], candidate_job, sequence[pos]]
            vec = job_vectors[window_jobs].mean(axis=0)

        win_cos = cosine_similarity(vec, trimmed_means)
        win_norm_profile = to_binary_vector_trimmed_normality(
            vec, trimmed_means, trimmed_stds
        )
        win_jac = jaccard_similarity(win_norm_profile, baseline_normality_profile)
        return w1 * win_cos + w2 * win_jac

    # fixed order by descending combined similarity
    init_combined = w1 * init_cos + w2 * init_jac
    order = list(np.argsort(-init_combined))

    sequence = []
    for candidate_job in order:
        best_cost = float("inf")
        best_sequence_candidate = None
        for pos in range(len(sequence) + 1):
            new_seq = sequence[:pos] + [candidate_job] + sequence[pos:]
            ms = calculate_makespan(new_seq, op_data, n_machine)
            local_sim = local_window_similarity(sequence, pos, candidate_job)
            cost = ms - alpha * local_sim
            if cost < best_cost:
                best_cost = cost
                best_sequence_candidate = new_seq
        sequence = best_sequence_candidate

    ms = calculate_makespan(sequence, op_data, n_machine)
    return sequence, ms


####################################
# NEH baseline
####################################
def neh_heuristic(op_data, n_machine):
    """
    Standard NEH heuristic for PFSP:
      - Sort jobs by total processing time (descending).
      - Insert each job at the position that minimizes makespan.
    """
    job_vectors = np.array([[op[1] for op in job] for job in op_data], dtype=np.float32)
    totals = job_vectors.sum(axis=1)
    order = list(np.argsort(-totals))

    sequence = []
    for candidate_job in order:
        best_ms = float("inf")
        best_seq = None
        for pos in range(len(sequence) + 1):
            new_seq = sequence[:pos] + [candidate_job] + sequence[pos:]
            ms = calculate_makespan(new_seq, op_data, n_machine)
            if ms < best_ms:
                best_ms = ms
                best_seq = new_seq
        sequence = best_seq

    ms = calculate_makespan(sequence, op_data, n_machine)
    return sequence, ms


# --------------------------- parallel grid search utils --------------------------- #
_G_OP_DATA = None
_G_N_MACHINE = None


def _init_pool(op_data, n_machine):
    global _G_OP_DATA, _G_N_MACHINE
    _G_OP_DATA = op_data
    _G_N_MACHINE = n_machine


def _eval_param(params):
    """
    Worker: evaluate one parameter combo.
    Returns (trim_ratio, w1, w2, alpha, makespan, computation_time, error)
    """
    trim_ratio, w1, alpha = params
    w2 = 1 - w1
    try:
        start = time()
        _, ms = cjh_heuristic(
            _G_OP_DATA,
            _G_N_MACHINE,
            w1=w1,
            w2=w2,
            alpha=float(alpha),
            trim_ratio=trim_ratio,
        )
        comp = time() - start
        return trim_ratio, w1, w2, alpha, ms, comp, None
    except Exception as e:
        return trim_ratio, w1, w2, alpha, None, None, repr(e)


def _round_key(trim_ratio, w1, alpha):
    return (round(float(trim_ratio), 4), round(float(w1), 4), int(alpha))


def _safe_float(value):
    try:
        return float(value)
    except Exception:
        return None


def grid_search(
    op_data,
    n_machine,
    problem_name,
    trim_values,
    w1_values,
    alpha_values,
    output_csv,
    max_workers=None,
    chunksize=50,
    resume=True,
):
    """
    Grid search over (trim_ratio, w1, alpha) and save results to CSV.
    """
    processed_params = {}
    best_makespan = float("inf")
    best_params = None
    best_time = 0.0
    completed_tests = 0

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    if resume and os.path.exists(output_csv):
        try:
            existing = pd.read_csv(output_csv)
            for _, row in existing.iterrows():
                tr = _safe_float(row.get("trim_ratio"))
                w1 = _safe_float(row.get("w1"))
                alpha = _safe_float(row.get("alpha"))
                ms = _safe_float(row.get("makespan"))
                if tr is None or w1 is None or alpha is None or ms is None:
                    continue
                processed_params[_round_key(tr, w1, alpha)] = ms
            if not existing.empty:
                valid = existing.dropna(subset=["makespan", "trim_ratio", "w1", "alpha"])
                if not valid.empty:
                    min_idx = valid["makespan"].idxmin()
                    best_makespan = float(valid.loc[min_idx, "makespan"])
                    best_params = {
                        "trim_ratio": float(valid.loc[min_idx, "trim_ratio"]),
                        "w1": float(valid.loc[min_idx, "w1"]),
                        "w2": float(valid.loc[min_idx, "w2"]),
                        "alpha": float(valid.loc[min_idx, "alpha"]),
                    }
                    best_time = float(valid.loc[min_idx, "computation_time"])
                    completed_tests = len(valid)
        except Exception as e:
            print(f"Failed to read existing CSV: {e}")
    else:
        with open(output_csv, "w", encoding="utf-8") as f:
            f.write("trim_ratio,w1,w2,alpha,makespan,computation_time\n")

    total_tests = len(trim_values) * len(w1_values) * len(alpha_values)
    if len(processed_params) >= total_tests:
        print(f"{problem_name}: all combinations already evaluated.")
        final_result = {
            "instance": problem_name,
            "jobs": len(op_data),
            "machines": n_machine,
            "best_trim_ratio": best_params["trim_ratio"] if best_params else "N/A",
            "best_w1": best_params["w1"] if best_params else "N/A",
            "best_w2": best_params["w2"] if best_params else "N/A",
            "best_alpha": best_params["alpha"] if best_params else "N/A",
            "best_makespan": best_makespan,
            "best_computation_time": best_time,
            "csv_filename": output_csv,
            "total_tests": len(processed_params),
        }
        return None, best_makespan, final_result

    remaining_params = [
        (tr, w1, a)
        for tr in trim_values
        for w1 in w1_values
        for a in alpha_values
        if _round_key(tr, w1, a) not in processed_params
    ]

    if not max_workers:
        max_workers = multiprocessing.cpu_count()

    print(f"\n{problem_name} - Grid Search")
    print(f"Total tests: {total_tests:,}")
    print(f"Remaining: {len(remaining_params):,}")
    print(f"Workers: {max_workers}")

    csv_file = open(output_csv, "a", encoding="utf-8")

    pbar = tqdm(total=len(remaining_params), desc=f"{problem_name} Grid Search")
    test_count = completed_tests

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_pool,
        initargs=(op_data, n_machine),
    ) as ex:
        for res in ex.map(_eval_param, remaining_params, chunksize=chunksize):
            trim_ratio, w1, w2, alpha, ms, computation_time, err = res
            test_count += 1

            if err or ms is None:
                csv_file.write(
                    f"{trim_ratio:.4f},{w1:.4f},{w2:.4f},{alpha},ERROR,ERROR\n"
                )
                csv_file.flush()
                pbar.update(1)
                continue

            csv_file.write(
                f"{trim_ratio:.4f},{w1:.4f},{w2:.4f},{alpha},{ms},{computation_time:.6f}\n"
            )
            csv_file.flush()
            processed_params[_round_key(trim_ratio, w1, alpha)] = ms

            if ms < best_makespan:
                best_makespan = ms
                best_params = {
                    "trim_ratio": trim_ratio,
                    "w1": w1,
                    "w2": w2,
                    "alpha": alpha,
                }
                best_time = computation_time
                pbar.set_postfix(best_makespan=f"{ms:.2f}")
                print(
                    f"\nNew best: trim={trim_ratio:.4f}, w1={w1:.4f}, "
                    f"w2={w2:.4f}, alpha={alpha}, makespan={ms}"
                )

            pbar.update(1)

    pbar.close()
    csv_file.close()

    final_result = {
        "instance": problem_name,
        "jobs": len(op_data),
        "machines": n_machine,
        "best_trim_ratio": best_params["trim_ratio"] if best_params else "N/A",
        "best_w1": best_params["w1"] if best_params else "N/A",
        "best_w2": best_params["w2"] if best_params else "N/A",
        "best_alpha": best_params["alpha"] if best_params else "N/A",
        "best_makespan": best_makespan,
        "best_computation_time": best_time,
        "csv_filename": output_csv,
        "total_tests": test_count,
    }

    return None, best_makespan, final_result
