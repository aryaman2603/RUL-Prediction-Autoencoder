"""Where does each engine's FIRST alert fall (healthy vs degraded)? + FD001 variance-only control."""
import numpy as np, torch
from scripts.run_ablation import prepare, evaluate
from src.anomaly.conformal import apply_conformal_thresholds, fit_conformal_thresholds_per_regime
from src.anomaly.reconstruction import normalized_anomaly_scores, window_scores_numpy
from src.data.normalization import transform_by_regime
from src.data.splits import split_by_engine
from src.data.healthy_region import select_healthy_region
from src.data.loaders import load_train, load_test, load_test_rul
from src.data.windows import create_windows
from src.data.regimes import assign_regimes
from src.models.conditioned_autoencoder import RegimeConditionedAutoencoder

W, _, life = prepare("FD001")
s = {k: W[True, k].X.astype(np.float32).var(axis=(1, 2)) for k in ("train", "val", "test")}
print("FD001 variance-only", evaluate(s, W[True, "test"], life))

ck = torch.load("results/checkpoints/fd002_ae_regime_v001.pt", weights_only=False)
cols, km, stats = ck["feature_cols"], ck["regime_model"], ck["normalization_stats"]
m = RegimeConditionedAutoencoder(30, 24, 16); m.load_state_dict(ck["model_state_dict"]); m.eval()
def run(df, labels):
    d = df.copy(); d[cols] = d[cols].astype(float); d["operating_regime"] = assign_regimes(d, km)
    w = create_windows(transform_by_regime(d, stats), window_size=30, stride=1, feature_cols=cols, label_cols=labels)
    X = torch.tensor(w.X, dtype=torch.float32)
    with torch.no_grad(): rec, _ = m(X, X[:, -1, :3])
    return w, normalized_anomaly_scores(w.X, window_scores_numpy(X, rec))
_, va = split_by_engine(load_train("FD002"), val_frac=0.15, seed=42)
vw, vs = run(select_healthy_region(va, 0.85), ["operating_regime"])
conf = fit_conformal_thresholds_per_regime(vs, vw.engine_ids, vw.y[:, 0].astype(int), target_coverage=0.95, min_engines=2, all_regimes=range(6))
W, _, life = prepare("FD002")
from src.evaluation.evaluation_runner import label_anomalous_by_life_fraction
te = label_anomalous_by_life_fraction(load_test("FD002"), load_test_rul("FD002"), healthy_frac=0.85)
tw, ts = run(te, ["is_anomalous", "operating_regime"])
y = tw.y[:, 0].astype(bool)
print("positives", y.sum(), "of", len(y), "engines with any degraded window", len(np.unique(tw.engine_ids[y])), "of", len(np.unique(tw.engine_ids)))
for name, al in (("fixed", ts > ck["threshold_value"]), ("conformal", apply_conformal_thresholds(ts, tw.y[:, 1].astype(int), conf))):
    healthy_first, det, lead, det_deg, lead_deg = 0, 0, [], 0, []
    for e in np.unique(tw.engine_ids):
        k = tw.engine_ids == e
        if (al & k).any():
            i = np.where(al & k)[0]; j = i[np.argmin(tw.end_cycles[i])]
            det += 1; lead.append(life.loc[e] - tw.end_cycles[j]); healthy_first += not y[j]
        i = np.where(al & k & y)[0]
        if len(i): det_deg += 1; lead_deg.append(life.loc[e] - tw.end_cycles[i].min())
    print(name, "P", al[y].sum() / al.sum(), "R", al[y].mean(), "FAR", al[~y].mean(), "| detected", det, "first alert healthy", healthy_first,
          "mean lead", np.mean(lead), "| degraded-only: detected", det_deg, "lead", np.mean(lead_deg) if lead_deg else None)
