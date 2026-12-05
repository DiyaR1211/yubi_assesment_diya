"""One-command entrypoint: python -m src.main"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import pipeline as P
from .report import make_report

N_UNIVERSE = 20_000
N_STREAM = 6_000
SEED = 0
SWEEP_N = 5_000
SWEEP_SEEDS = range(10)
OUT_DIR = Path("reports")


def main() -> None:
    t0 = time.perf_counter()
    A = P.experiment_calm(N_UNIVERSE, SEED)
    eng = A["_engine"]
    B = P.experiment_stress(eng, N_STREAM, SEED)
    C = P.experiment_seed_sweep(SWEEP_N, SWEEP_SEEDS)
    D = P.experiment_speed(eng)
    A = {k: v for k, v in A.items() if not k.startswith("_")}
    res = {"env": P.environment(SEED, N_UNIVERSE), "A": A, "B": B, "C": C, "D": D}
    res["total_runtime_seconds"] = time.perf_counter() - t0

    OUT_DIR.mkdir(exist_ok=True)
    slim = {**res, "B": {**B, "rolling": "see report"}}   # keep results.json small
    (OUT_DIR / "results.json").write_text(json.dumps(slim, indent=2, default=float))
    path = make_report(res, OUT_DIR)

    o = A["levels"]["0.1"]["ours"]
    print(f"coverage@90%: {o['coverage_all']:.3f} | stress last quarter: "
          f"static {B['static']['coverage_last_quarter']:.3f}, ACI {B['aci']['coverage_last_quarter']:.3f}")
    print(f"10-seed coverage: {C['coverage_mean']:.3f} +/- {C['coverage_std']:.3f}")
    print(f"throughput: {D['throughput_bonds_per_sec']:.0f} bonds/s")
    print(f"total runtime: {res['total_runtime_seconds']:.1f}s -> {path}")


if __name__ == "__main__":
    main()