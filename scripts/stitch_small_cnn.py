"""Stitching between small CNNs trained on different 3D Shapes factors (CPU).

Question: when network A is stitched into network B at some depth with a
closed-form map, which of B's factors still come out right? And does the answer
depend on the map: a rotation (Plato's Key) versus a rotation between whitened
spaces versus the best linear map?

Phases (run in order, each one caches its output):

    python scripts/stitch_small_cnn.py prepare
    python scripts/stitch_small_cnn.py train
    python scripts/stitch_small_cnn.py stitch
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from demiurgo.analysis.stitching import MAPS, apply_map, fit_map, to_rows
from demiurgo.data.shapes3d import FACTOR_COLUMNS
from demiurgo.models.small_cnn import STAGES, SmallCNN

ROOT = Path(__file__).resolve().parents[1]
H5_PATH = ROOT / "data/raw/3dshapes.h5"
CACHE = ROOT / "data/raw/3dshapes_32px_n60000_seed0.npz"
CKPT_DIR = ROOT / "runs/stitching_small_cnn/checkpoints"
OUT_DIR = ROOT / "results/stitching_small_cnn"

N_TRAIN, N_FIT, N_TEST = 40_000, 10_000, 10_000

# name -> (factors it is trained on, seed). Factors () means untrained.
MODELS = {
    **{f"spec_{f}_s0": ((f,), 0) for f in FACTOR_COLUMNS},
    "spec_shape_s1": (("shape",), 1),
    "spec_floor_hue_s1": (("floor_hue",), 1),
    "spec_wall_hue_s1": (("wall_hue",), 1),
    "multi_s0": (FACTOR_COLUMNS, 0),
    "multi_s1": (FACTOR_COLUMNS, 1),
    "untrained_s0": ((), 0),
    "untrained_s1": ((), 1),
}


# --------------------------------------------------------------------------- data
def prepare(_: argparse.Namespace) -> None:
    if CACHE.exists():
        print(f"{CACHE} already exists")
        return
    rng = np.random.default_rng(0)
    with h5py.File(H5_PATH, "r") as f:
        images, labels = f["images"], f["labels"][:]
        total = images.shape[0]
        chosen = np.sort(rng.choice(total, N_TRAIN + N_FIT + N_TEST, replace=False))
        out = np.empty((chosen.size, 3, 32, 32), dtype=np.uint8)
        chunk, done = 40_000, 0
        for start in range(0, total, chunk):
            idx = chosen[(chosen >= start) & (chosen < start + chunk)]
            if idx.size == 0:
                continue
            block = images[start : start + chunk][idx - start].astype(np.float32)
            small = block.reshape(-1, 32, 2, 32, 2, 3).mean(axis=(2, 4))
            out[done : done + idx.size] = np.rint(small).transpose(0, 3, 1, 2)
            done += idx.size
            print(f"read {start + chunk}/{total}", flush=True)
    classes = np.stack(
        [np.unique(np.round(labels[:, c], 4), return_inverse=True)[1] for c in range(6)],
        axis=1,
    )[chosen].astype(np.int64)
    order = rng.permutation(chosen.size)  # so the splits are not in grid order
    np.savez(CACHE, images=out[order], classes=classes[order], index=chosen[order])
    print(f"saved {CACHE}")


def load_data() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    data = np.load(CACHE)
    x = torch.from_numpy(data["images"]).float().div_(255).sub_(0.5)
    y = torch.from_numpy(data["classes"])
    cuts = np.cumsum([0, N_TRAIN, N_FIT, N_TEST])
    names = ("train", "fit", "test")
    return {n: (x[a:b], y[a:b]) for n, a, b in zip(names, cuts[:-1], cuts[1:])}


# -------------------------------------------------------------------------- train
def train(args: argparse.Namespace) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    x, y = data["train"]
    x_test, y_test = data["test"]
    for name, (factors, seed) in MODELS.items():
        path = CKPT_DIR / f"{name}.pt"
        if args.only and name not in args.only:
            continue
        if not factors:
            continue  # untrained models are rebuilt from their seed
        if path.exists():
            print(f"{name}: exists")
            continue
        torch.manual_seed(seed)
        model = SmallCNN(factors)
        start = time.time()
        if factors:
            opt = torch.optim.Adam(model.parameters(), lr=2e-3)
            steps = args.epochs * (len(x) // args.batch)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
            gen = torch.Generator().manual_seed(seed)
            model.train()
            for epoch in range(args.epochs):
                perm = torch.randperm(len(x), generator=gen)
                for i in range(len(x) // args.batch):
                    idx = perm[i * args.batch : (i + 1) * args.batch]
                    logits = model(x[idx])
                    loss = sum(
                        F.cross_entropy(logits[f], y[idx, FACTOR_COLUMNS.index(f)])
                        for f in factors
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()
                print(f"{name} epoch {epoch} loss {loss.item():.3f} "
                      f"({time.time() - start:.0f}s)", flush=True)
        model.eval()
        acc = evaluate(model, x_test, y_test)
        print(f"{name}: test accuracy {acc}", flush=True)
        torch.save({"state": model.state_dict(), "factors": factors, "seed": seed,
                    "test_accuracy": acc}, path)


@torch.no_grad()
def evaluate(model: SmallCNN, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    logits = batched(lambda b: model(b), x)
    return {f: (logits[f].argmax(1) == y[:, FACTOR_COLUMNS.index(f)]).float().mean().item()
            for f in model.factors}


def batched(fn, x: torch.Tensor, size: int = 500):
    outs = [fn(x[i : i + size]) for i in range(0, len(x), size)]
    if isinstance(outs[0], dict):
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
    return torch.cat(outs)


def load_models() -> dict[str, SmallCNN]:
    """Every model with a checkpoint, plus the untrained ones (built from their seed)."""
    models = {}
    for name, (factors, seed) in MODELS.items():
        path = CKPT_DIR / f"{name}.pt"
        if path.exists():
            ckpt = torch.load(path)
            model = SmallCNN(tuple(ckpt["factors"]))
            model.load_state_dict(ckpt["state"])
        elif not factors:
            torch.manual_seed(seed)
            model = SmallCNN(factors)
        else:
            print(f"{name}: no checkpoint, skipped")
            continue
        models[name] = model.eval().requires_grad_(False)
    return models


# ------------------------------------------------------------------------- stitch
@torch.no_grad()
def stitch(args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    x_fit, y_fit = (t[: args.n_fit] for t in data["fit"])
    x_test, y_test = (t[: args.n_test] for t in data["test"])
    models = load_models()
    donors = list(models)
    receivers = [n for n in models if models[n].factors]
    rows, probe_rows = [], []

    for stage in STAGES:
        t0 = time.time()
        h_fit = {n: batched(lambda b: m.features(b, stage), x_fit) for n, m in models.items()}
        h_test = {n: batched(lambda b: m.features(b, stage), x_test) for n, m in models.items()}

        # What each donor contains at this stage: linear probes on pooled features.
        for name in donors:
            for factor, acc in probe(h_fit[name], y_fit, h_test[name], y_test).items():
                probe_rows.append({"stage": stage, "model": name, "factor": factor,
                                   "probe_accuracy": acc})

        rng = torch.Generator().manual_seed(0)
        for receiver in receivers:
            model_b = models[receiver]
            shape_b = tuple(h_test[receiver].shape)
            rows_b = to_rows(h_fit[receiver])
            keep = subsample(rows_b.shape[0], args.max_rows, rng)
            for donor in donors:
                rows_a = to_rows(h_fit[donor])
                # Control: the same images in a different order, so positions match
                # but the content does not.
                perm = torch.randperm(len(x_fit), generator=rng)
                rows_shuffled = to_rows(h_fit[donor][perm])
                for kind in (*MAPS, "shuffled"):
                    if kind == "shuffled":
                        m = fit_map(rows_shuffled[keep], rows_b[keep], "procrustes")
                    else:
                        m = fit_map(rows_a[keep], rows_b[keep], kind)
                    stitched = apply_map(m, h_test[donor], shape_b)
                    logits = batched(lambda b: model_b.resume(b, stage), stitched)
                    for factor in model_b.factors:
                        target = y_test[:, FACTOR_COLUMNS.index(factor)]
                        acc = (logits[factor].argmax(1) == target).float().mean().item()
                        rows.append({"stage": stage, "donor": donor, "receiver": receiver,
                                     "map": kind, "factor": factor, "accuracy": acc})
        print(f"{stage}: done in {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT_DIR / "stitching.csv", index=False)
        pd.DataFrame(probe_rows).to_csv(OUT_DIR / "probes.csv", index=False)

    accs = {n: torch.load(CKPT_DIR / f"{n}.pt")["test_accuracy"]
            for n in models if (CKPT_DIR / f"{n}.pt").exists()}
    (OUT_DIR / "test_accuracy.json").write_text(json.dumps(accs, indent=2))


def subsample(n: int, k: int, gen: torch.Generator) -> torch.Tensor:
    return torch.randperm(n, generator=gen)[:k] if n > k else torch.arange(n)


def probe(h_fit, y_fit, h_test, y_test) -> dict[str, float]:
    """Multinomial logistic regression per factor on spatially pooled features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    pool = lambda h: h.mean(dim=(2, 3)) if h.ndim == 4 else h
    scaler = StandardScaler().fit(pool(h_fit).numpy())
    a, b = scaler.transform(pool(h_fit).numpy()), scaler.transform(pool(h_test).numpy())
    out = {}
    for c, factor in enumerate(FACTOR_COLUMNS):
        clf = LogisticRegression(max_iter=300, C=1.0).fit(a, y_fit[:, c].numpy())
        out[factor] = float((clf.predict(b) == y_test[:, c].numpy()).mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    sub = parser.add_subparsers(dest="phase", required=True)
    sub.add_parser("prepare").set_defaults(fn=prepare)
    p = sub.add_parser("train")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--only", nargs="*", help="train only these models")
    p.set_defaults(fn=train)
    p = sub.add_parser("stitch")
    p.add_argument("--n-fit", type=int, default=2000)
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--max-rows", type=int, default=100_000)
    p.set_defaults(fn=stitch)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.fn(args)


if __name__ == "__main__":
    main()
