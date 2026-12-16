"""Ablation: regime embedding x per-regime normalization (+ no-model control).

Usage (from repo root): python -m scripts.run_ablation --fd-id FD002 --seeds 42 0 1 2 3
Data split and K-Means are fixed at seed 42; only model init/shuffling varies.
"""
import argparse, json
from pathlib import Path
import numpy as np, torch

from src.anomaly.fixed_threshold import apply_fixed_threshold, fit_fixed_threshold
from src.anomaly.reconstruction import normalized_anomaly_scores, window_scores_numpy
from src.data.healthy_region import select_healthy_region
from src.data.loaders import load_test, load_test_rul, load_train
from src.data.normalization import fit_normalizer, fit_regime_normalizer, transform, transform_by_regime
from src.data.regimes import assign_regimes, fit_regime_model
from src.data.schema import SENSOR_COLUMNS, SETTING_COLUMNS
from src.data.splits import split_by_engine
from src.data.windows import create_windows
from src.evaluation.evaluation_runner import compute_engine_total_life, evaluate_detection, label_anomalous_by_life_fraction
from src.models.autoencoder import DenseAutoencoder
from src.models.conditioned_autoencoder import RegimeConditionedAutoencoder
from src.utils.seed import set_seed

COLS = [*SETTING_COLUMNS, *SENSOR_COLUMNS]
# name: (embedding, per-regime norm, embedding input)
CONFIGS = {
    "vanilla_global": (False, False, None),
    "vanilla_regimenorm": (False, True, None),
    "emb_global": (True, False, "model_norm"),
    "emb_regimenorm": (True, True, "model_norm"),        # the model in the paper
    "emb_regimenorm_globalsettings": (True, True, "global_norm"),
}

def prepare(fd):
    tr, va = split_by_engine(load_train(fd), val_frac=0.15, seed=42)
    tr, va = select_healthy_region(tr, 0.85), select_healthy_region(va, 0.85)
    te_raw, rul = load_test(fd), load_test_rul(fd)
    te = label_anomalous_by_life_fraction(te_raw, rul, healthy_frac=0.85)
    km = fit_regime_model(tr, condition_cols=list(SETTING_COLUMNS), n_regimes=6, seed=42)
    dfs = {"train": tr, "val": va, "test": te}
    for k, d in dfs.items():
        d = d.copy(); d[COLS] = d[COLS].astype(float); d["operating_regime"] = assign_regimes(d, km); dfs[k] = d
    g = fit_normalizer(dfs["train"], COLS)
    r = fit_regime_normalizer(dfs["train"], COLS, "operating_regime")
    out = {}
    for per_regime in (False, True):
        for k, d in dfs.items():
            n = transform_by_regime(d, r) if per_regime else transform(d, g)
            out[per_regime, k] = create_windows(n, window_size=30, stride=1, feature_cols=COLS,
                                                label_cols=["is_anomalous"] if k == "test" else None)
    gset = {k: torch.tensor(create_windows(transform(d, g), window_size=30, stride=1, feature_cols=COLS).X[:, -1, :3],
                            dtype=torch.float32) for k, d in dfs.items()}
    return out, gset, compute_engine_total_life(te_raw, rul)

def train(model, X, S, seed, epochs=100, bs=128, patience=10):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3); mse = torch.nn.MSELoss()
    f = lambda x, s: model(x)[0] if S is None else model(x, s)[0]
    best, state, wait = float("inf"), None, 0
    for _ in range(epochs):
        model.train(); perm = torch.randperm(len(X["train"]))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; opt.zero_grad()
            mse(f(X["train"][b], None if S is None else S["train"][b]), X["train"][b]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = mse(f(X["val"], None if S is None else S["val"]), X["val"]).item()
        if v < best:
            best, wait, state = v, 0, {k: t.clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
        if wait >= patience: break
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return {k: f(X[k], None if S is None else S[k]) for k in X}

def evaluate(scores, test_w, life, lam=None):
    """Same threshold rule everywhere: lambda giving val alert rate closest to 3%."""
    cands = [fit_fixed_threshold(scores["train"], l) for l in (0.5, 1.0, 1.5, 2.0, 2.5)]
    th = (fit_fixed_threshold(scores["train"], lam) if lam is not None else
          min(cands, key=lambda t: abs(apply_fixed_threshold(scores["val"], t).mean() - 0.03)))
    r = evaluate_detection(test_w.y.flatten(), scores["test"], apply_fixed_threshold(scores["test"], th),
                           test_w.engine_ids, test_w.end_cycles, life)
    return dict(lam=th.lambda_, precision=r.precision, recall=r.recall, f1=r.f1, roc_auc=r.roc_auc,
                far=r.false_alarm_rate)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--fd-id", default="FD002")
    p.add_argument("--seeds", type=int, nargs="+", default=[42]); a = p.parse_args()
    torch.set_num_threads(1)
    W, gset, life = prepare(a.fd_id)
    path = Path(f"results/logs/{a.fd_id.lower()}_ablation.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    for per_regime in (False, True):   # no-model control: score = Var(X)
        s = {k: W[per_regime, k].X.astype(np.float32).var(axis=(1, 2)) for k in ("train", "val", "test")}
        res[f"variance_only_{'regimenorm' if per_regime else 'global'}"] = evaluate(s, W[per_regime, "test"], life)
    for seed in a.seeds:
        for name, (emb, per_regime, src) in CONFIGS.items():
            key = f"{name}|{seed}"
            if key in res: continue
            set_seed(seed)
            X = {k: torch.tensor(W[per_regime, k].X, dtype=torch.float32) for k in ("train", "val", "test")}
            S = None
            if emb:
                S = gset if src == "global_norm" else {k: X[k][:, -1, :3] for k in X}
                model = RegimeConditionedAutoencoder(30, 24, 16)
            else:
                model = DenseAutoencoder(window_size=30, n_features=24, latent_dim=16, hidden_dims=(64, 32))
            recon = train(model, X, S, seed)
            raw = {k: window_scores_numpy(X[k], recon[k]) for k in X}
            norm = {k: normalized_anomaly_scores(W[per_regime, k].X.astype(np.float32), raw[k]) for k in X}
            tw = W[per_regime, "test"]
            res[key] = {"normalized": evaluate(norm, tw, life), "raw": evaluate(raw, tw, life),
                        "normalized_lam2.5": evaluate(norm, tw, life, 2.5)}
            path.write_text(json.dumps(res, indent=1))
            n = res[key]["normalized"]
            print(key, {k: round(v, 3) for k, v in n.items()}, "raw_auc", round(res[key]["raw"]["roc_auc"], 3), flush=True)
    path.write_text(json.dumps(res, indent=1))
    for k in res:
        if k.startswith("variance"): print(k, {m: round(v, 3) for m, v in res[k].items()})

if __name__ == "__main__":
    main()
