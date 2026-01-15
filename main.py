import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from cjh import read_instance, cjh_heuristic, grid_search, neh_heuristic


def resolve_instance_path(name_or_path, root_dir):
    """
    Accepts a file path, a filename, or a Taillard id like '20_5_1'.
    """
    if os.path.isfile(name_or_path):
        return os.path.abspath(name_or_path)

    candidate = os.path.join(root_dir, name_or_path)
    if os.path.isfile(candidate):
        return candidate

    bench_dir = os.path.join(root_dir, "benchmarks")
    candidate = os.path.join(bench_dir, name_or_path)
    if os.path.isfile(candidate):
        return candidate

    # Taillard shorthand: 20_5_1 -> test_20_5_1.txt
    if "_" in name_or_path and not name_or_path.endswith(".txt"):
        candidate = os.path.join(root_dir, f"test_{name_or_path}.txt")
        if os.path.isfile(candidate):
            return candidate
        candidate = os.path.join(bench_dir, f"test_{name_or_path}.txt")
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(f"Instance not found: {name_or_path}")


def instance_label(path):
    name = os.path.splitext(os.path.basename(path))[0]
    if name.startswith("test_"):
        return name[len("test_") :]
    return name


def normalize_instance_id(name):
    base = name
    if base.startswith("test_"):
        base = base[len("test_") :]
    if base.endswith(".txt"):
        base = base[: -len(".txt")]
    return base


def float_range(start, end, step):
    if step <= 0:
        raise ValueError("Step must be positive.")
    if end < start:
        raise ValueError("End must be >= start.")
    values = np.arange(start, end + 1e-12, step)
    return [round(float(v), 4) for v in values]


def int_range(start, end, step):
    if step <= 0:
        raise ValueError("Step must be positive.")
    if end < start:
        raise ValueError("End must be >= start.")
    return list(range(int(start), int(end) + 1, int(step)))


def run_fixed(instances, trim_ratio, w1, alpha, print_seq, save_schedule, output_dir):
    for path in instances:
        n_jobs, n_machines, op_data = read_instance(path)
        w2 = 1 - w1
        seq, ms = cjh_heuristic(
            op_data, n_machines, w1=w1, w2=w2, alpha=alpha, trim_ratio=trim_ratio
        )
        label = instance_label(path)
        print(f"\n[{label}] makespan = {ms}")
        print(f"  trim_ratio={trim_ratio} w1={w1} w2={w2} alpha={alpha}")
        if print_seq:
            print("  sequence:", " ".join(map(str, seq)))
        if save_schedule:
            os.makedirs(output_dir, exist_ok=True)
            out_path = os.path.join(output_dir, f"schedule_{label}.txt")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(f"makespan: {ms}\n")
                f.write("sequence:\n")
                f.write(" ".join(map(str, seq)) + "\n")
            print(f"  saved: {out_path}")


def load_fixed_params_by_group(csv_path):
    df = pd.read_csv(csv_path)
    required = {"group", "trim_ratio", "w1", "w2", "alpha"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")
    params = {}
    for group, sub in df.groupby("group"):
        uniq = sub[["trim_ratio", "w1", "w2", "alpha"]].drop_duplicates()
        if len(uniq) != 1:
            raise ValueError(
                f"Group {group} has {len(uniq)} unique param rows; expected 1."
            )
        row = uniq.iloc[0]
        params[group] = {
            "trim_ratio": float(row["trim_ratio"]),
            "w1": float(row["w1"]),
            "w2": float(row["w2"]),
            "alpha": float(row["alpha"]),
        }
    return params


def run_fixed_by_group(instances, params_csv, print_seq, save_schedule, output_dir):
    params = load_fixed_params_by_group(params_csv)
    for path in instances:
        label = instance_label(path)
        parts = label.split("_")
        if len(parts) < 3:
            raise ValueError(f"Unexpected instance label: {label}")
        group = f"{parts[0]}_{parts[1]}"
        if group not in params:
            raise ValueError(f"No fixed params for group: {group}")
        p = params[group]

        n_jobs, n_machines, op_data = read_instance(path)
        seq, ms = cjh_heuristic(
            op_data,
            n_machines,
            w1=p["w1"],
            w2=p["w2"],
            alpha=p["alpha"],
            trim_ratio=p["trim_ratio"],
        )

        print(f"\n[{label}] makespan = {ms}")
        print(
            f"  group={group} trim_ratio={p['trim_ratio']} "
            f"w1={p['w1']} w2={p['w2']} alpha={p['alpha']}"
        )
        if print_seq:
            print("  sequence:", " ".join(map(str, seq)))
        if save_schedule:
            os.makedirs(output_dir, exist_ok=True)
            out_path = os.path.join(output_dir, f"schedule_{label}.txt")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(f"makespan: {ms}\n")
                f.write("sequence:\n")
                f.write(" ".join(map(str, seq)) + "\n")
            print(f"  saved: {out_path}")

def run_neh(instances, output_csv, include_seq):
    rows = []
    for path in instances:
        n_jobs, n_machines, op_data = read_instance(path)
        label = instance_label(path)
        start = time.time()
        seq, ms = neh_heuristic(op_data, n_machines)
        elapsed = time.time() - start
        row = {
            "instance": label,
            "jobs": n_jobs,
            "machines": n_machines,
            "makespan": ms,
            "computation_time": elapsed,
        }
        if include_seq:
            row["sequence"] = " ".join(map(str, seq))
        rows.append(row)
        print(f"[{label}] NEH makespan = {ms} ({elapsed:.4f}s)")

    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Saved NEH results to: {output_csv}")


def run_grid(
    instances,
    trim_values,
    w1_values,
    alpha_values,
    output_dir,
    prefix,
    max_workers,
    chunksize,
    resume,
    summary_csv,
):
    results = []
    for path in instances:
        n_jobs, n_machines, op_data = read_instance(path)
        label = instance_label(path)
        output_csv = os.path.join(output_dir, f"{prefix}_{label}.csv")
        _, best_ms, result = grid_search(
            op_data,
            n_machines,
            label,
            trim_values,
            w1_values,
            alpha_values,
            output_csv=output_csv,
            max_workers=max_workers,
            chunksize=chunksize,
            resume=resume,
        )
        result["instance_path"] = path
        results.append(result)
        print(f"Saved grid results to: {output_csv}")
        print(f"Best makespan: {best_ms}")

    if summary_csv:
        os.makedirs(os.path.dirname(summary_csv), exist_ok=True)
        pd.DataFrame(results).to_csv(summary_csv, index=False)
        print(f"Summary saved to: {summary_csv}")




def build_parser():
    parser = argparse.ArgumentParser(
        description="Cosine-Jaccard Heuristic (CJH) runner",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Grid search
    grid = subparsers.add_parser("grid", help="Grid search over trim/w1/alpha")
    grid.add_argument("--instance", action="append", required=True)
    grid.add_argument("--trim-start", type=float, default=0.0)
    grid.add_argument("--trim-end", type=float, default=0.4)
    grid.add_argument("--trim-step", type=float, default=0.01)
    grid.add_argument("--w1-start", type=float, default=0.0)
    grid.add_argument("--w1-end", type=float, default=1.0)
    grid.add_argument("--w1-step", type=float, default=0.01)
    grid.add_argument("--alpha-start", type=int, default=0)
    grid.add_argument("--alpha-end", type=int, default=100)
    grid.add_argument("--alpha-step", type=int, default=1)
    grid.add_argument("--output-dir", default="results")
    grid.add_argument("--prefix", default="CJH_grid_search_results")
    grid.add_argument("--max-workers", type=int, default=None)
    grid.add_argument("--chunksize", type=int, default=50)
    grid.add_argument("--no-resume", action="store_true")
    grid.add_argument("--summary-csv", default=None)

    # Fixed parameters
    fixed = subparsers.add_parser("fixed", help="Run with fixed parameters")
    fixed.add_argument("--instance", action="append", required=True)
    fixed.add_argument("--print-seq", action="store_true")
    fixed.add_argument("--save-schedule", action="store_true")
    fixed.add_argument("--output-dir", default="results")
    fixed.add_argument(
        "--params-csv",
        default="problem_size_fixed_params/group_best_params_per_instance_vs_NEH.csv",
        help="CSV with group-level fixed params",
    )

    # Select (manual params) mode
    select = subparsers.add_parser("select", help="Select parameters manually")
    select.add_argument("--instance", action="append", required=True)
    select.add_argument("--trim", type=float, required=True)
    select.add_argument("--w1", type=float, required=True)
    select.add_argument("--alpha", type=float, required=True)
    select.add_argument("--print-seq", action="store_true")
    select.add_argument("--save-schedule", action="store_true")
    select.add_argument("--output-dir", default="results")

    # NEH baseline
    neh = subparsers.add_parser("neh", help="Run NEH baseline and save CSV")
    neh.add_argument("--instance", action="append", required=True)
    neh.add_argument("--output-csv", default="neh/neh_results.csv")
    neh.add_argument("--include-seq", action="store_true")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    root_dir = os.path.dirname(os.path.abspath(__file__))

    instances = [resolve_instance_path(x, root_dir) for x in args.instance]

    if args.mode == "fixed":
        run_fixed_by_group(
            instances,
            params_csv=args.params_csv,
            print_seq=args.print_seq,
            save_schedule=args.save_schedule,
            output_dir=args.output_dir,
        )
        return

    if args.mode == "grid":
        trim_values = float_range(args.trim_start, args.trim_end, args.trim_step)
        w1_values = float_range(args.w1_start, args.w1_end, args.w1_step)
        alpha_values = int_range(args.alpha_start, args.alpha_end, args.alpha_step)
        run_grid(
            instances,
            trim_values=trim_values,
            w1_values=w1_values,
            alpha_values=alpha_values,
            output_dir=args.output_dir,
            prefix=args.prefix,
            max_workers=args.max_workers,
            chunksize=args.chunksize,
            resume=not args.no_resume,
            summary_csv=args.summary_csv,
        )
        return

    if args.mode == "select":
        run_fixed(
            instances,
            trim_ratio=args.trim,
            w1=args.w1,
            alpha=args.alpha,
            print_seq=args.print_seq,
            save_schedule=args.save_schedule,
            output_dir=args.output_dir,
        )
        return

    if args.mode == "neh":
        run_neh(
            instances,
            output_csv=args.output_csv,
            include_seq=args.include_seq,
        )
        return

    print(f"Unknown mode: {args.mode}")
    sys.exit(1)


if __name__ == "__main__":
    main()
