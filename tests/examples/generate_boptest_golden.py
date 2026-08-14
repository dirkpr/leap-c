"""Generate golden reference outputs for the BOPTEST planner regression test.

Runs ``BoptestPlanner`` on a deterministic grid of synthetic observations and
stores inputs and outputs (``u0``, ``x``, ``u``, ``value``) in
``golden/boptest_planner_golden.npz``. The regression test in
``test_boptest.py`` rebuilds the observations from the stored inputs and
checks that the planner reproduces the stored outputs.

Regenerate only when a behavior change of the planner is intended::

    uv run --extra test python tests/examples/generate_boptest_golden.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

# Make the repo-root ``boptest_mpc`` package importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from boptest_mpc.planner import BoptestPlanner, BoptestPlannerConfig  # noqa: E402

N_HORIZON = 8

GOLDEN_PATH = Path(__file__).parent / "golden" / "boptest_planner_golden.npz"


def build_cases() -> list[dict]:
    """Deterministic observation grid: scalar sweeps, one batch, one warm-start."""
    cases: list[dict] = []
    for t_zone in (288.0, 290.0, 293.0, 296.0):
        for t_amb in (268.15, 278.15):
            for price in (0.05, 0.2, 0.6):
                cases.append(
                    {
                        "batch_size": 1,
                        "t_zone": [t_zone],
                        "t_amb": t_amb,
                        "solar": 50.0,
                        "price": price,
                        "t_lower": 294.15,
                        "t_upper": 297.15,
                        "warmstart": False,
                    }
                )
    cases.append(
        {
            "batch_size": 4,
            "t_zone": [288.0, 291.0, 294.0, 297.0],
            "t_amb": 273.15,
            "solar": 120.0,
            "price": 0.3,
            "t_lower": 294.15,
            "t_upper": 297.15,
            "warmstart": False,
        }
    )
    # Two-step case pinning warm-start behavior (second solve reuses ctx).
    cases.append(
        {
            "batch_size": 1,
            "t_zone": [289.5],
            "t_amb": 275.15,
            "solar": 0.0,
            "price": 0.15,
            "t_lower": 294.15,
            "t_upper": 297.15,
            "warmstart": True,
        }
    )
    return cases


def make_obs(case: dict) -> dict:
    n_fc = N_HORIZON + 1
    batch_size = int(case["batch_size"])
    forecast = {
        name: torch.full((batch_size, n_fc), float(case[key]), dtype=torch.float64)
        for name, key in (
            ("T_amb", "t_amb"),
            ("solar", "solar"),
            ("price", "price"),
            ("T_lower", "t_lower"),
            ("T_upper", "t_upper"),
        )
    }
    state = torch.tensor(case["t_zone"], dtype=torch.float64).reshape(batch_size, 1)
    return {"state": state, "forecast": forecast}


def run_case(planner: BoptestPlanner, case: dict) -> dict[str, np.ndarray]:
    obs = make_obs(case)
    ctx, u0, x, u, value = planner.forward(obs)
    if case["warmstart"]:
        ctx, u0, x, u, value = planner.forward(obs, ctx=ctx)
    return {
        "u0": u0.detach().cpu().numpy().astype(np.float64),
        "x": x.detach().cpu().numpy().astype(np.float64),
        "u": u.detach().cpu().numpy().astype(np.float64),
        "value": value.detach().cpu().numpy().astype(np.float64),
    }


def main() -> None:
    planner = BoptestPlanner(cfg=BoptestPlannerConfig(N_horizon=N_HORIZON))
    cases = build_cases()

    arrays: dict[str, np.ndarray] = {"n_cases": np.array(len(cases))}
    for i, case in enumerate(cases):
        arrays[f"case{i}_batch_size"] = np.array(case["batch_size"])
        arrays[f"case{i}_t_zone"] = np.asarray(case["t_zone"], dtype=np.float64)
        for key in ("t_amb", "solar", "price", "t_lower", "t_upper"):
            arrays[f"case{i}_{key}"] = np.array(float(case[key]))
        arrays[f"case{i}_warmstart"] = np.array(case["warmstart"])
        for name, value in run_case(planner, case).items():
            arrays[f"case{i}_{name}"] = value

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GOLDEN_PATH, **arrays)
    print(f"Wrote {len(cases)} golden cases to {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
