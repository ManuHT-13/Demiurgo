"""Two follow-ups to stitch_small_cnn.py.

    python scripts/unpaired_small_cnn.py sweep        # how many pairs, how much regularisation
    python scripts/unpaired_small_cnn.py wasserstein  # whitened rotation without any pairs

``sweep``: closed-form maps fitted with 25 to 5000 paired images, with several
eps (whitening) and ridge (affine) values, plus ``affine_cov``: the affine map
followed by a recolouring to B's covariance (tests whether the affine map loses
because it shrinks the variance).

``wasserstein``: A and B see *disjoint* image sets. Each side is whitened with
its own statistics; the rotation between the whitened clouds comes from optimal
transport (Wasserstein Procrustes) with several initialisations, and the best
one is picked by transport cost, which needs no labels and no pairs. Reported
against the paired whitened rotation (the oracle).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stitch_small_cnn import CKPT_DIR, batched, load_data, load_models  # noqa: E402

from demiurgo.analysis.stitching import (  # noqa: E402
    LinearMap, _orthogonal, _sym_power, apply_map, fit_map, random_orthogonal, to_rows,
)
from demiurgo.analysis.unpaired import (  # noqa: E402
    Whitener, assignment_cost, compose, gromov_wasserstein, rotation_from_plan,
    wasserstein_procrustes,
)
from demiurgo.data.shapes3d import FACTOR_COLUMNS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stitching_small_cnn"


def pairs_for(seeds: list[int]) -> list[tuple[str, str]]:
    out = []
    for s in seeds:
        out += [(f"spec_floor_hue_s{s}", f"spec_wall_hue_s{s}"),
                (f"spec_wall_hue_s{s}", f"spec_floor_hue_s{s}")]
    return out


@torch.no_grad()
def stitch_accuracy(m: LinearMap, model_b, stage, h_a_test, shape_b, y_test) -> float:
    stitched = apply_map(m, h_a_test, shape_b)
    logits = batched(lambda b: model_b.resume(b, stage), stitched)
    (factor,) = model_b.factors
    return (logits[factor].argmax(1) == y_test[:, FACTOR_COLUMNS.index(factor)]).float().mean().item()


def affine_cov(rows_a, rows_b, ridge, eps=1e-3) -> LinearMap:
    m = fit_map(rows_a, rows_b, "affine", ridge=ridge)
    a = rows_a.double() - m.mean_a
    out = a @ m.W.T
    cov_out = out.T @ out / out.shape[0]
    b = rows_b.double() - m.mean_b
    cov_b = b.T @ b / b.shape[0]
    T = _sym_power(cov_b, 0.5, eps) @ _sym_power(cov_out, -0.5, eps)
    return LinearMap(W=T @ m.W, mean_a=m.mean_a, mean_b=m.mean_b)


# -------------------------------------------------------------------------- sweep
@torch.no_grad()
def sweep(args) -> None:
    data = load_data()
    x_fit, _ = data["fit"]
    x_test, y_test = (t[: args.n_test] for t in data["test"])
    models = load_models()
    rows = []
    for donor, receiver in pairs_for(args.seeds):
        if donor not in models or receiver not in models:
            print(f"skip {donor}->{receiver}")
            continue
        for stage in args.stages:
            t0 = time.time()
            ma, mb = models[donor], models[receiver]
            n_max = max(args.n_images)
            h_a = batched(lambda b: ma.features(b, stage), x_fit[:n_max])
            h_b = batched(lambda b: mb.features(b, stage), x_fit[:n_max])
            h_a_test = batched(lambda b: ma.features(b, stage), x_test)
            shape_b = (args.n_test, *h_b.shape[1:])
            for rep in range(args.reps):
                order = torch.randperm(n_max, generator=torch.Generator().manual_seed(rep))
                for n in args.n_images:
                    idx = order[:n]
                    ra, rb = to_rows(h_a[idx]), to_rows(h_b[idx])
                    configs = [("procrustes", None, fit_map(ra, rb, "procrustes"))]
                    configs += [("whitened", e, fit_map(ra, rb, "whitened", eps=e)) for e in args.eps]
                    configs += [("affine", r, fit_map(ra, rb, "affine", ridge=r)) for r in args.ridge]
                    configs += [("affine_cov", r, affine_cov(ra, rb, r)) for r in args.ridge]
                    for kind, reg, m in configs:
                        acc = stitch_accuracy(m, mb, stage, h_a_test, shape_b, y_test)
                        rows.append(dict(donor=donor, receiver=receiver, stage=stage, rep=rep,
                                         n_images=n, map=kind, reg=reg, accuracy=acc))
            print(f"{donor}->{receiver} {stage}: {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "sweep.csv", index=False)


# -------------------------------------------------------------------- wasserstein
@torch.no_grad()
def wasserstein(args) -> None:
    data = load_data()
    x_fit, _ = data["fit"]
    x_test, y_test = (t[: args.n_test] for t in data["test"])
    # Disjoint image sets: A never sees B's images.
    x_a, x_b = x_fit[: args.n_side], x_fit[5000 : 5000 + args.n_side]
    models = load_models()
    rows = []
    for donor, receiver in pairs_for(args.seeds):
        if donor not in models or receiver not in models:
            print(f"skip {donor}->{receiver}")
            continue
        ma, mb = models[donor], models[receiver]
        for stage in args.stages:
            t0 = time.time()
            h_a = batched(lambda b: ma.features(b, stage), x_a)
            h_b = batched(lambda b: mb.features(b, stage), x_b)
            h_a_test = batched(lambda b: ma.features(b, stage), x_test)
            shape_b = (args.n_test, *h_b.shape[1:])
            ra, rb = to_rows(h_a), to_rows(h_b)
            wa, wb = Whitener.fit(ra), Whitener.fit(rb)

            # Oracle: whitened rotation from pairs (same images through both).
            h_b_same = batched(lambda b: mb.features(b, stage), x_a)
            oracle_R = _orthogonal(wb(to_rows(h_b_same)), wa(ra))

            for view in args.views:
                xa, xb = points(view, h_a, h_b, wa, wb, args.n_points)
                oracle_cost, _ = assignment_cost(xa @ oracle_R.T, xb)
                results = []
                gen = torch.Generator().manual_seed(0)
                d = xa.shape[1]
                inits = {"identity": torch.eye(d, dtype=torch.float64)}
                for k in range(args.restarts):
                    inits[f"random{k}"] = random_orthogonal(d, d, gen)
                if "gw" in args.inits:
                    sub = slice(0, min(1000, xa.shape[0]))
                    plan = gromov_wasserstein(xa[sub], xb[sub])
                    inits["gw"] = rotation_from_plan(xa[sub], xb[sub], plan)
                inits["oracle_start"] = oracle_R  # does the oracle survive the optimisation?
                for name, R0 in inits.items():
                    R, cost = wasserstein_procrustes(xa, xb, R0)
                    acc = stitch_accuracy(compose(wa, wb, R), mb, stage, h_a_test, shape_b, y_test)
                    err = (R - oracle_R).norm().item() / np.sqrt(d)
                    results.append((name, cost, acc, err))
                    rows.append(dict(donor=donor, receiver=receiver, stage=stage, view=view,
                                     init=name, ot_cost=cost, oracle_cost=oracle_cost,
                                     accuracy=acc, dist_to_oracle=err))
                oracle_acc = stitch_accuracy(compose(wa, wb, oracle_R), mb, stage, h_a_test, shape_b, y_test)
                chosen = min((r for r in results if r[0] != "oracle_start"), key=lambda r: r[1])
                rows.append(dict(donor=donor, receiver=receiver, stage=stage, view=view,
                                 init="ORACLE", ot_cost=oracle_cost, oracle_cost=oracle_cost,
                                 accuracy=oracle_acc, dist_to_oracle=0.0))
                print(f"{donor}->{receiver} {stage} {view}: oracle acc {oracle_acc:.3f} "
                      f"cost {oracle_cost:.3f} | unpaired pick {chosen[0]} acc {chosen[2]:.3f} "
                      f"cost {chosen[1]:.3f} | {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(OUT / "wasserstein.csv", index=False)


def points(view, h_a, h_b, wa, wb, n_points):
    """Whitened point clouds. 'positions': one point per (image, position).
    'pooled': one point per image (mean over positions, then whitened with the
    per-position statistics, which a 1x1 map commutes with)."""
    gen = torch.Generator().manual_seed(1)
    if view == "positions":
        xa, xb = wa(to_rows(h_a)), wb(to_rows(h_b))
    elif view == "pooled":
        pool = lambda h: h.mean(dim=(2, 3)) if h.ndim == 4 else h
        xa, xb = wa(pool(h_a)), wb(pool(h_b))
    else:
        raise ValueError(view)
    n = min(n_points, xa.shape[0], xb.shape[0])
    ia = torch.randperm(xa.shape[0], generator=gen)[:n]
    ib = torch.randperm(xb.shape[0], generator=gen)[:n]
    return xa[ia], xb[ib]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--n-test", type=int, default=2000)
    sub = parser.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("sweep")
    p.add_argument("--stages", nargs="+", default=["block2", "block3"])
    p.add_argument("--n-images", type=int, nargs="+", default=[25, 50, 100, 200, 500, 1000, 2000, 5000])
    p.add_argument("--eps", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    p.add_argument("--ridge", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    p.add_argument("--reps", type=int, default=2)
    p.set_defaults(fn=sweep)
    p = sub.add_parser("wasserstein")
    p.add_argument("--stages", nargs="+", default=["block3", "block2"])
    p.add_argument("--views", nargs="+", default=["pooled", "positions"])
    p.add_argument("--n-side", type=int, default=2000)
    p.add_argument("--n-points", type=int, default=2000)
    p.add_argument("--restarts", type=int, default=5)
    p.add_argument("--inits", nargs="*", default=["gw"])
    p.set_defaults(fn=wasserstein)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    args.fn(args)


if __name__ == "__main__":
    main()
