"""Plan and run paired synthetic benchmarks for exhaustive search heuristics."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations, product
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from modelSelector.criterion import AIC, AIC_c, BIC, Mallows_Cp
from modelSelector.model import LinearRegressionModel
from modelSelector.selection_aglorithm.jumping_backwards_exhaustive_search import _CandidateSpace


DESIGNS = ("identifiable", "pairwise-sums")
BASELINE = "backward-only"
CRITERIA = ("AICc", "AIC", "BIC", "Cp")
CRITERION_LABELS = {"AICc": "AICc", "AIC": "AIC", "BIC": "BIC", "Cp": "Mallows' Cp"}
SUMS_ONLY_PLAN_VERSION = 3


@dataclass(frozen=True)
class Method:
    name: str
    backward: bool
    forward_search: bool = True
    pruning: str = "off"
    larger_only: bool = False


METHODS = [Method(BASELINE, backward=True, forward_search=False)]
for backward, pruning in product((True, False), ("off", "reverse", "saliency", "one-step")):
    for larger_only in ((False, True) if pruning != "off" else (False,)):
        name = f"{'B' if backward else 'N'}-{pruning}"
        METHODS.append(Method(name + ("-larger" if larger_only else ""), backward,
                              pruning=pruning, larger_only=larger_only))
METHODS_BY_NAME = {method.name: method for method in METHODS}


def size(mask: int) -> int:
    return bin(mask).count("1")


def tolerance(score: float) -> float:
    return max(1e-8, 1e-12 * abs(score))


def generate_data(case: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adapt the notebook's orthogonal and pairwise-sum generators."""
    n, p, support_size = (case[name] for name in ("observations", "features", "support"))
    dependent = case["design"] == "pairwise-sums"
    rng = np.random.default_rng([case["seed"], int(dependent), p, support_size, case["replicate"]])
    basis_size = p
    if dependent:
        if p < 4:
            raise ValueError("A rank-deficient design of distinct pairwise sums needs at least four features")
        basis_size = (p + 1) // 2
        while basis_size * (basis_size - 1) // 2 < p:
            basis_size += 1
    draws = rng.normal(size=(n, basis_size))
    basis, _ = np.linalg.qr(draws - draws.mean(axis=0))
    base = np.sqrt(n) * basis
    x = base
    if dependent:
        # With four columns, a four-cycle preserves a linear dependency.
        pairs = product(range(2), range(2, 4)) if p == 4 else combinations(range(basis_size), 2)
        pool = np.column_stack([base[:, i] + base[:, j] for i, j in pairs])
        x = pool[:, rng.choice(pool.shape[1], p, replace=False)]
    support = np.sort(rng.choice(p, support_size, replace=False))
    signal = x[:, support].sum(axis=1)
    noise = rng.normal(size=n)
    noise -= noise.mean()
    noise -= basis @ (basis.T @ noise)
    noise *= signal.std() / (np.sqrt(case["snr"]) * noise.std())
    return x, signal + noise, support


@dataclass(frozen=True)
class Fit:
    scores: tuple[float, ...]
    ranking: tuple[int, ...]


class Calibrations:
    """Cache deterministic fits across methods and criteria."""

    def __init__(self, x: np.ndarray, y: np.ndarray, saliency: str, criteria=CRITERIA):
        self.x, self.y, self.saliency = x, y, saliency
        self.n, self.p = x.shape
        self.full = (1 << self.p) - 1
        self.bits = tuple(1 << index for index in reversed(range(self.p)))
        full_model = self.fit_model(self.full)
        calculators = {"AICc": AIC_c(), "AIC": AIC(), "BIC": BIC()}
        if "Cp" in criteria:
            if not math.isfinite(full_model.rss) or full_model.rss <= 0:
                raise ValueError("Mallows' Cp requires a positive finite full-model RSS")
            calculators["Cp"] = Mallows_Cp(full_model)
        self.criteria = tuple(calculators[name] for name in criteria)

        zero_loss = LinearRegressionModel("M_")
        zero_loss.nll = zero_loss.rss = 0.0
        zero_loss.n_data = self.n
        self.penalties = [[] for _ in self.criteria]
        for k in range(self.p + 1):
            zero_loss.n_params = k
            for criterion, penalties in zip(self.criteria, self.penalties):
                penalties.append(float(criterion(zero_loss)))
        self.cache = {self.full: self.summarize_fit(full_model)}

    def model_id(self, mask: int) -> str:
        return f"M_{mask:0{self.p}b}"

    def fit_model(self, mask: int) -> LinearRegressionModel:
        model = LinearRegressionModel(self.model_id(mask))
        model.fit(data_x=self.x, data_y=self.y)
        return model

    def summarize_fit(self, model: LinearRegressionModel) -> Fit:
        ranked = sorted(model.get_submodel_saliencies(saliency=self.saliency),
                        key=lambda item: item[1], reverse=True)
        scores = tuple(float(criterion(model)) for criterion in self.criteria)
        if not all(map(math.isfinite, scores)):
            raise ValueError(f"Nonfinite criterion for {model.id}")
        return Fit(scores, tuple(self.bits[index] for index, _ in ranked))

    def __getitem__(self, mask: int) -> Fit:
        if mask not in self.cache:
            self.cache[mask] = self.summarize_fit(self.fit_model(mask))
        return self.cache[mask]


class Search:
    """Run one heuristic with its own fitted and remaining candidates."""

    def __init__(self, calibrations: Calibrations, method: Method, criterion_index: int):
        self.calibrations = calibrations
        self.method = method
        self.criterion_index = criterion_index
        self.penalties = calibrations.penalties[criterion_index]
        self.pending = _CandidateSpace(calibrations.p)
        self.fitted: dict[int, Fit] = {}
        self.depth: Counter[int] = Counter()
        self.counts: Counter[str] = Counter()
        self.best = calibrations.full
        self.best_score = math.inf

    def excludes_size(self, mask: int, target_size: int) -> bool:
        # Optimal NLL and RSS can only get worse as parameters are fixed.
        lower_bound = self.score(mask) - self.penalties[size(mask)] + self.penalties[target_size]
        return lower_bound > self.best_score + tolerance(self.best_score)

    def score(self, mask: int) -> float:
        return self.fitted[mask].scores[self.criterion_index]

    def exclude(self, mask: int) -> None:
        count = size(mask)
        previous = depth = self.depth[mask]
        for dropped in range(previous + 1, count + 1):
            if not self.excludes_size(mask, count - dropped):
                break
            depth = dropped
        if depth == previous:
            return
        self.depth[mask] = depth
        if mask == self.calibrations.full:
            self.pending.max_size = count - depth - 1
        else:
            self.pending.exclude_submodels(mask, previous, depth)

    def fit(self, mask: int, phase: str) -> None:
        fit = self.calibrations[mask]
        self.fitted[mask] = fit
        self.pending.discard(mask)
        self.counts[phase] += 1
        score = fit.scores[self.criterion_index]
        # Match ModelSelectionResult: an exact tie keeps the first model fitted.
        if score < self.best_score:
            self.best, self.best_score = mask, score
            for fitted_mask in self.fitted:
                self.exclude(fitted_mask)
        else:
            self.exclude(mask)

    def forward_prune(self, current: int) -> None:
        full = self.calibrations.full
        target_size = size(current)
        if current == full or (self.method.larger_only and target_size <= size(self.best)):
            return
        if self.method.pruning == "one-step":
            if not self.pending.has_pending_submodels(full):
                return
            for bit in self.calibrations.bits:
                extension = current | bit
                if extension not in self.fitted:
                    self.fit(extension, "forward_pruning")
            return

        closest = min((mask for mask in self.fitted if mask != current and mask & current == current), key=size)
        local = [bit for bit in self.fitted[closest].ranking if not current & bit]
        other = [bit for bit in self.fitted[full].ranking if not closest & bit]
        if self.method.pruning == "reverse":
            local.reverse()
            other.reverse()
        extension = current
        for bit in local + other:
            extension |= bit
            if extension not in self.fitted:
                if not self.pending.has_pending_submodels(extension):
                    continue
                self.fit(extension, "forward_pruning")
            if not self.excludes_size(extension, target_size):
                break

    def run(self) -> dict:
        current = self.calibrations.full
        self.fit(current, "initial")
        remaining = self.pending.remaining()
        while True:
            children = []
            if self.method.backward:
                children = [current ^ bit for bit in self.fitted[current].ranking
                            if current ^ bit in self.pending]
                for child in children:
                    self.fit(child, "backward")
            if self.method.forward_search:
                prefix = 0
                for bit in self.fitted[current].ranking:
                    prefix |= bit
                    if prefix in self.pending:
                        self.fit(prefix, "forward_search")
            if self.method.pruning != "off":
                self.forward_prune(current)
            if children:
                current = min(children, key=lambda mask: (self.score(mask), mask))
                continue
            next_mask = next(remaining, None)
            if next_mask is None:
                break
            current = next_mask
            self.fit(current, "exhaustive")
        return {
            "method": self.method.name,
            "fits": len(self.fitted),
            "best_model": self.calibrations.model_id(self.best),
            "best_score": self.best_score,
            **{phase: self.counts[phase] for phase in
               ("initial", "backward", "forward_search", "forward_pruning", "exhaustive")},
        }


def atomic_json(path: Path, value: dict) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except Exception:
            temporary.unlink()
            raise
    temporary.replace(path)


def plan(args: argparse.Namespace) -> None:
    if args.seed < 0 or args.replicates < 1 or args.verify_up_to < 0:
        raise ValueError("Use a nonnegative seed and verification limit, and at least one replicate")
    if min(args.features) < 4 or max(args.features) + 1 >= args.observations:
        raise ValueError("Each feature count must be at least 4 and below observations minus one")
    if not args.even_supports and (min(args.support) < 1 or max(args.support) > min(args.features)):
        raise ValueError("Support sizes must be positive and fit every feature count")
    if any(not math.isfinite(snr) or snr <= 0 for snr in args.snr):
        raise ValueError("SNR values must be positive and finite")
    cases = []
    support_sizes = sorted(set(args.support))
    feature_support = (
        (features, support)
        for features in sorted(set(args.features))
        for support in (range(2, features + 1, 2) if args.even_supports else support_sizes)
    )
    for design, (features, support), snr, replicate in product(
        DESIGNS, feature_support, sorted(set(args.snr)), range(args.replicates)
    ):
        cases.append(dict(index=len(cases), design=design, features=features, support=support, snr=snr,
                          observations=args.observations, seed=args.seed, replicate=replicate,
                          verify=features <= args.verify_up_to, saliency=args.saliency))
    methods = [METHODS_BY_NAME[name] for name in dict.fromkeys(args.methods)] if args.methods else METHODS
    manifest = {"version": SUMS_ONLY_PLAN_VERSION, "criteria": list(CRITERIA),
                "methods": [asdict(method) for method in methods], "cases": cases}
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / "cases").mkdir(exist_ok=True)
    path = args.directory / "plan.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("This directory already has a different plan. Choose a new directory")
    atomic_json(path, manifest)
    print(f"{len(cases)} paired cases. Slurm array bounds: 0-{len(cases) - 1}")


def run_case(case: dict, methods: list[Method], criteria=CRITERIA) -> dict:
    x, y, support = generate_data(case)
    rank = int(np.linalg.matrix_rank(x))
    if (rank == case["features"]) != (case["design"] == "identifiable"):
        raise RuntimeError(f"Unexpected design rank for case {case['index']}: {rank}")
    fits = Calibrations(x, y, case["saliency"], criteria)
    results, oracles = [], {}
    for index, name in enumerate(criteria):
        rows = [dict(criterion=name, **Search(fits, method, index).run()) for method in methods]
        best = min(row["best_score"] for row in rows)
        oracle = None
        if case["verify"]:
            scores = [fits[mask].scores[index] for mask in range(fits.full + 1)]
            best = min(scores)
            oracle = {"best_score": best, "tied_models": sum(abs(score - best) <= tolerance(best) for score in scores)}
        for row in rows:
            if abs(row["best_score"] - best) > tolerance(best):
                raise RuntimeError(f"Case {case['index']} method {row['method']} missed best {name} {best:.12g}")
        oracles[name] = oracle
        results.extend(rows)
    return {"case": case, "rank": rank, "true_support": support.tolist(), "oracles": oracles, "results": results}


def run(args: argparse.Namespace) -> None:
    manifest = json.loads((args.directory / "plan.json").read_text())
    methods = [Method(**entry) for entry in manifest["methods"]]
    criteria = manifest.get("criteria", ["AICc"])
    cases = manifest["cases"]
    if args.case is not None:
        if not 0 <= args.case < len(cases):
            raise ValueError(f"Case index must be between 0 and {len(cases) - 1}")
        cases = [cases[args.case]]
    for case in cases:
        path = args.directory / "cases" / f"{case['index']:06d}.json"
        if path.exists():
            print(f"Case {case['index']} already complete", flush=True)
            continue
        if case["design"] == "pairwise-sums" and manifest.get("version", 1) < SUMS_ONLY_PLAN_VERSION:
            raise ValueError("This plan uses the previous pairwise design. Create a new plan in a fresh directory.")
        result = run_case(case, methods, criteria)
        if "criteria" not in manifest:
            # Keep resumed AICc-only plans compatible with their existing shards.
            oracle = result.pop("oracles")["AICc"]
            if oracle:
                oracle["best_aicc"] = oracle.pop("best_score")
            result["oracle"] = oracle
            for row in result["results"]:
                row.pop("criterion")
                row["best_aicc"] = row.pop("best_score")
        atomic_json(path, result)
        print(f"Case {case['index']} complete", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    create = commands.add_parser("plan", help="write the experiment plan")
    create.add_argument("directory", type=Path)
    create.add_argument("--features", nargs="+", type=int, default=[8, 12, 16])
    support = create.add_mutually_exclusive_group()
    support.add_argument("--support", nargs="+", type=int, default=[2, 4, 6],
                         help="explicit support sizes to use for every feature count (default: 2 4 6)")
    support.add_argument("--even-supports", action="store_true",
                         help="use every positive even support size up to each feature count")
    create.add_argument("--methods", nargs="+", choices=tuple(METHODS_BY_NAME), metavar="METHOD",
                        help="run only the listed methods (default: all methods)")
    create.add_argument("--snr", nargs="+", type=float, default=[5, 30])
    create.add_argument("--replicates", type=int, default=8)
    create.add_argument("--observations", type=int, default=100)
    create.add_argument("--seed", type=int, default=2024)
    create.add_argument("--saliency", choices=("hessian", "coefficient"), default="hessian")
    create.add_argument("--verify-up-to", type=int, default=12)
    create.set_defaults(command=plan)
    worker = commands.add_parser("run", help="run a case or all cases from the plan")
    worker.add_argument("directory", type=Path)
    worker.add_argument("--case", type=int)
    worker.set_defaults(command=run)
    args = parser.parse_args()
    try:
        args.command(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
