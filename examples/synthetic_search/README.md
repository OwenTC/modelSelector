# Exhaustive search heuristic benchmark

Run the commands from the ModelSelector repository root. Use a Python environment with the project's dependencies installed. The plotting and reporting command also needs Matplotlib and ReportLab.

```bash
python -m pip install -e . matplotlib reportlab
```

## Submit to Slurm

```bash
python -m examples.synthetic_search.benchmark plan runs/synthetic-search
sbatch --array=0-287%32 examples/synthetic_search/benchmark.sbatch runs/synthetic-search
```

Use the array bounds printed by `plan` if you change the settings. The default plan has 288 tasks and runs all 15 methods. Each task generates one dataset, runs the selected methods for AICc, AIC, BIC, and Mallows' Cp, and writes one result file atomically. You can resubmit missing tasks or the whole array. Workers skip completed cases. Set `PYTHON` to the path of a cluster Python environment if it differs from the `python` on your path. Supply any account, partition, and time overrides required by your site to `sbatch`.

Use a new run directory for the sums-only design. The report can still read completed older runs. To finish a partial run with the previous pairwise design, use the code version that created its plan.

## Use all even support sizes

```bash
python -m examples.synthetic_search.benchmark plan runs/synthetic-even \
    --features 8 16 32 --even-supports
```

The planner pairs each feature count with its own support sizes. The 8-feature cases use 2 through 8, the 16-feature cases use 2 through 16, and the 32-feature cases use 2 through 32, all in steps of two. With the default SNRs and replicates this produces 896 cases (`0-895`). Use `--support` to supply an explicit list shared by every feature count.

## Select methods

```bash
python -m examples.synthetic_search.benchmark plan runs/synthetic-selected \
    --methods B-off B-reverse N-reverse
sbatch --array=0-287%32 examples/synthetic_search/benchmark.sbatch runs/synthetic-selected
```

Each task runs exactly the methods listed. Method selection sets the work inside a task, so the array still has one task per dataset. Use a new run directory when changing the method list of an existing plan. The report uses `backward-only` as the reference if included and otherwise uses the first listed method.

## Generate the report

After the tasks complete, generate the plots, report, and CSV.

```bash
python -m examples.synthetic_search.report runs/synthetic-search
```

The output is under `runs/synthetic-search/report`. `calibration_comparison.pdf` has separate count and paired-savings plots for each criterion. `synthetic_search_report.pdf` summarizes gains and losses by method and condition within each criterion. `results.csv` has one row per dataset, criterion, and method, with fit counts, the best score, and the exhaustive check where enabled. Mallows' Cp is labeled `Cp` in the CSV. The report command checks that all planned cases have finished.

## Run locally

The earlier example results used this 96-case grid with the previous pairwise generator. These commands rerun the grid with sums-only predictors.

```bash
python -m examples.synthetic_search.benchmark plan runs/synthetic-local \
    --features 6 10 --support 2 4 6 --replicates 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m examples.synthetic_search.benchmark run runs/synthetic-local
python -m examples.synthetic_search.report runs/synthetic-local
```

`plan --help` lists the controls for candidate counts, support sizes, signal-to-noise ratios, replicates, sample size, root seed, saliency, and exhaustive verification. Each search stores one bit per candidate. At 32 features the bitmap alone takes 512 MiB per array task, plus cached fits and Python overhead. Total search time can still grow exponentially when few candidates are pruned.

## What is compared

The backward-only baseline fits the full model, runs backward deletion, and examines remaining unexcluded models in descending size. Within each criterion, all methods use the same pruning bounds and exhaustive fallback. The 14 experimental variants always run forward searching from the empty mask in descending saliency order. The experimental options are crossed as follows.

| Option | Settings |
| --- | --- |
| Backward search | Off or on. When on, fit the unexcluded one-parameter deletions available at the start of the step and choose the best of those fits as the next current model. |
| Forward pruning | Off, reverse saliency (least salient first), saliency (most salient first), or one-step (fit every unseen immediate supermodel). |
| When to prune forward | At any current size, or only when the current model has more parameters than the best model so far. |

The method IDs start with `B` for backward search on and `N` for backward search off. The `-larger` suffix marks the size gate, evaluated after backward deletion and forward searching. Ordered forward pruning ranks missing parameters using the smallest calibrated proper supermodel containing the current model. The full model's ranking orders any remaining parameters. An ordered extension is fitted when it still has a pending proper submodel, and the chain stops once the available bound fails to reach the current size. One-step pruning tries all immediate supermodels regardless of that bound. Already calibrated models are reused.

## Data and verification

The identifiable generator uses the notebook's centered orthogonal design. Every predictor in the rank-deficient design is the sum of two distinct orthogonal basis variables. The generator samples pairs without replacement and checks the realized rank. This design requires at least four features. Both designs use random unit-coefficient supports and centered noise projected off the basis span and scaled to the requested SNR. The benchmark uses the package's linear model and all four criterion implementations, with Hessian saliency by default. Parameter counts are the number of selected columns. Mallows' Cp uses the full model fitted to that dataset as its reference. These controlled designs test structural identifiability under the notebook's noise construction.

Each method starts from its own search state for each criterion and sees a model's score only when it calibrates that model. The worker shares deterministic fits across methods and criteria for computational efficiency. Reported counts are distinct calibrations per method and criterion. At or below `--verify-up-to` (12 by default), the worker enumerates every subset, including the empty model, and compares each criterion's minimum with every method. Larger cases are checked for agreement among methods within each criterion. Numerically tied optimal scores are accepted, including when different supports span the same signal.
