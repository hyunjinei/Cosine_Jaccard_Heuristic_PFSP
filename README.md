# Cosine–Jaccard Heuristic (CJH) for PFSP

Research‑ready implementation of the **Cosine–Jaccard Heuristic (CJH)** for the **Permutation Flow Shop Scheduling Problem (PFSP)**, plus a clean CLI to reproduce experiments, run fixed‑parameter variants, and generate NEH baselines.

---

## Highlights

- **CJH core algorithm** with cosine + Jaccard similarity and local‑window cost
- **NEH baseline** included for comparison
- **Batch‑friendly CLI** with CSV outputs
- **Benchmark‑ready layout** (Taillard instances in one folder)

---

## Repository Structure

```
benchmarks/                             Taillard PFSP instances (test_*.txt)
problem_size_fixed_params/              Fixed params per problem size (CSV)
results/                                Output folder for CJH runs (created as needed)
neh/                                    Output folder for NEH results (created as needed)
main.py                                 CLI entry point
cjh.py                                  Core CJH + NEH implementations
README.md
```

---

## Requirements

- Python 3.8+
- numpy
- pandas
- tqdm

Install:
```
pip install numpy pandas tqdm
```

---

## Benchmarks

Place Taillard instances in `benchmarks/` using the standard naming scheme:

```
test_20_5_1.txt
test_50_10_3.txt
test_100_5_10.txt
```

You can pass instances by:
- filename (`test_20_5_1.txt`)
- Taillard ID (`20_5_1`)
- full path

### Benchmark Data Availability

벤치마크 데이터는 아래 공개 저장소에서 다운로드할 수 있습니다.  
The benchmark datasets supported the findings of this study are openly available at:
```
http://mistic.heig-vd.ch/taillard/problems.dir/ordonnancement.dir/ordonnancement.html
```

---

## Quick Start

### 1) Fixed parameters (problem‑size fixed)
Uses group‑level parameters from:
`problem_size_fixed_params/group_best_params_per_instance_vs_NEH.csv`

```
python3 main.py fixed --instance 20_5_1
```

Multiple instances:
```
python3 main.py fixed --instance 20_5_1 --instance 20_5_2 --instance 20_5_3
```

### 2) Select (manual parameters)
Run CJH with your own parameters:
```
python3 main.py select --instance 20_5_1 --trim 0.2 --w1 0.85 --alpha 18
```

### 3) Grid search
Full sweep (expensive for many instances):
```
python3 main.py grid --instance 20_5_1 \
  --trim-start 0 --trim-end 0.4 --trim-step 0.01 \
  --w1-start 0 --w1-end 1 --w1-step 0.01 \
  --alpha-start 0 --alpha-end 100 --alpha-step 1 \
  --output-dir results/grid
```

Resume is **on by default** (existing CSV is reused).  
Disable resume:
```
python3 main.py grid --instance 20_5_1 --no-resume
```

---

## NEH Baseline

Generate NEH results as CSV:
```
python3 main.py neh --instance 20_5_1 --output-csv neh/neh_results.csv
```

Include the sequence column:
```
python3 main.py neh --instance 20_5_1 --include-seq
```

---

## Outputs

### CJH Grid Search CSV
Example output:
```
results/grid/CJH_grid_search_results_20_5_1.csv
```
Columns:
```
trim_ratio, w1, w2, alpha, makespan, computation_time
```

### NEH CSV
Default output:
```
neh/neh_results.csv
```
Columns:
```
instance, jobs, machines, makespan, computation_time, [sequence]
```

---

## Parameter Notes (Detailed)

The CJH scoring and insertion cost are defined as:

```
S = w1 * cosine_similarity + w2 * jaccard_similarity
cost(ℓ) = makespan(ℓ) - alpha * S_local(ℓ)
```

**Parameter meanings**

- `trim_ratio (γ)`  
  Trimming ratio used to compute the **baseline vector** (trimmed mean) and **normal range** (trimmed std).  
  A higher γ removes more extreme values per machine, making the baseline more robust to outliers.

- `w1`  
  Weight for **cosine similarity**, which measures global shape alignment of processing‑time vectors.  
  Higher `w1` emphasizes overall distribution pattern similarity across machines.

- `w2`  
  Weight for **Jaccard similarity**, which measures overlap of “normal‑range” machines.  
  In this implementation, `w2 = 1 - w1` (enforced in code).  
  Higher `w2` emphasizes overlap in normal‑load machine positions (bottleneck pattern similarity).

- `alpha (α)`  
  Weight for **local‑window similarity** during insertion.  
  `alpha = 0` reduces to NEH‑style insertion (makespan only).  
  Larger values prioritize placing jobs where the local window matches the baseline pattern.

**Practical ranges**

- `trim_ratio` in `[0.0, 0.4]` (used in this project’s grid search)
- `w1` in `[0.0, 1.0]` (and `w2 = 1 - w1`)
- `alpha` in `[0, 100]` for grid search; smaller values are faster to interpret, larger values emphasize neighborhood similarity

---

## Notation (Paper‑Style)

- `n` : number of jobs  
- `m` : number of machines  
- `p_{j,k}` : processing time of job `j` on machine `k`  
- `p_j` : processing‑time vector of job `j`, `p_j = (p_{j,1}, ..., p_{j,m})`  
- `p_b` : baseline vector (trimmed mean per machine)  
- `R_k` : normal range on machine `k` (`trimmed_mean ± trimmed_std`)  
- `A_j` : set of machines where job `j` falls in normal range  
- `S(·,·)` : combined similarity (cosine + Jaccard)  
- `S_loc(ℓ)` : local‑window similarity at insertion position `ℓ`  
- `C_max(π)` : makespan of sequence `π`  
- `α` : weight for local‑window similarity  
- `γ` : trimming ratio for baseline and normal range  

---

## Algorithm (Pseudocode Summary)

```
Input: jobs J, machines M, params (γ, w1, w2, α)
Output: permutation π and makespan C_max(π)

1. Compute baseline vector p_b using trimmed mean (γ).
2. Define normal range R_k for each machine using trimmed std (γ).
3. For each job j:
   - compute cosine similarity with p_b
   - compute Jaccard similarity with baseline normal profile
   - combine into score S(j) = w1*cos + w2*jac
4. Sort jobs by S(j) descending.
5. Initialize π = empty.
6. For each candidate job in sorted order:
   - for each insertion position ℓ in π:
       • compute makespan C_max(ℓ)
       • compute local‑window vector p_win(ℓ)
       • compute S_loc(ℓ)
       • cost(ℓ) = C_max(ℓ) − α * S_loc(ℓ)
   - insert at ℓ* that minimizes cost
7. Return π and C_max(π).
```

---

## Experimental Setup

All experiments were conducted on Taillard PFSP benchmark instances.  
Instances are stored in `benchmarks/` and follow the naming format `test_n_m_i.txt`.  
The CJH grid search sweeps:

- `trim_ratio (γ)` ∈ [0.0, 0.4]  
- `w1` ∈ [0.0, 1.0] (with `w2 = 1 − w1`)  
- `alpha (α)` ∈ [0, 100]  

Fixed‑parameter experiments use group‑level parameters per problem size from:

```
problem_size_fixed_params/group_best_params_per_instance_vs_NEH.csv
```

NEH baseline results are generated using:
```
python3 main.py neh --instance <instance_id>
```

---

## Performance Notes

- **Grid search is expensive** (hundreds of thousands of combinations).
- Use fewer instances or coarser steps for quick validation.
- NEH and fixed/selected CJH are fast for small‑to‑medium sizes.

---

## Citation

If you use this code in research, cite the corresponding paper or thesis (add official reference here).

---

## License

Add your license here (e.g., MIT, Apache‑2.0, or custom academic license).
