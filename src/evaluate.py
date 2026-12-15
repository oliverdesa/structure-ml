"""Leave-one-study-out evaluation with paired test resampling and matched controls."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from representations import aggregate, group_keys, lineage_breadth, matched_blocks, permute, represent, require


def fit_predict(x, y, train, estimator):
    """Learn the variable-column mask and all model parameters on the training fold."""
    x = x.to_numpy(dtype=float)
    keep = np.ptp(x[train], axis=0) > 0
    require(keep.any(), "No variable training features")
    if estimator == "Forest":
        model = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=42, n_jobs=2)
    elif estimator == "Logistic":
        model = make_pipeline(FunctionTransformer(lambda a: np.log1p(a * 1e6)), StandardScaler(),
                              LogisticRegression(C=1, solver="liblinear", max_iter=2000, random_state=42))
    else:
        raise ValueError(estimator)
    model.fit(x[train][:, keep], y[train])
    return model.predict_proba(x[~train][:, keep])[:, 1], keep.sum()


def paired_bootstrap(y, predictions, seed, n=2000):
    """Simultaneously resample all score columns with the same case/control indices."""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(y == i) for i in (1, 0)]
    m, k = map(len, idx)
    require(m > 0 and k > 0, "Both classes required")
    draws = np.concatenate([rng.choice(a, (n, len(a))) for a in idx], axis=1)
    boot = {}
    for name, scores in predictions.items():
        ranks = rankdata(scores[draws], axis=1)
        boot[name] = (ranks[:, :m].sum(axis=1) - m*(m+1)/2) / (m*k)
    return boot


def compare(frames, samples):
    rows = []
    y = samples.case.to_numpy()
    for fold, study in enumerate(samples.study.unique()):
        train = samples.study.ne(study).to_numpy()
        truth = y[~train]
        for model in ("Forest", "Logistic"):
            scores, counts = {}, {}
            for level, frame in frames.items():
                scores[level], counts[level] = fit_predict(frame, y, train, model)
            auc = {k: roc_auc_score(truth, v) for k, v in scores.items()}
            boot = paired_bootstrap(truth, scores, 42 + fold)
            for level in scores:
                low, high = np.quantile(boot[level], [.025, .975])
                diff = boot["Foldseek"] - boot[level]
                dl, dh = np.quantile(diff, [.025, .975])
                rows.append(dict(study=study, model=model, level=level, features=frames[level].shape[1],
                                 used=counts[level], train=train.sum(), cases=truth.sum(),
                                 controls=len(truth)-truth.sum(), auc=auc[level], lower=low, upper=high,
                                 average_precision=average_precision_score(truth, scores[level]),
                                 fold_minus_level=auc["Foldseek"]-auc[level], delta_low=dl, delta_high=dh))
    return pd.DataFrame(rows)


def within_family_controls(frames, mapping, labels, families, samples, trials):
    """Shuffle individual features or whole sequence groups. Reuse each map across studies."""
    rows = []
    y = samples.case.to_numpy()
    raw = frames["UniRef100"]
    codes = frames["Foldseek"].columns.get_indexer(group_keys(mapping, "structure"))
    require(codes.min() >= 0, "Unmapped feature")
    raw_labels = pd.Series(codes, index=raw.columns)
    for name, frame, original, family in [
            ("UniRef100", raw, raw_labels, mapping.family.to_numpy()),
            ("MMseqs2", frames["MMseqs2"], labels, families)]:
        blocks = [np.flatnonzero(family == f) for f in pd.unique(families)]
        rng = np.random.default_rng(20261215)
        for i in range(1, trials+1):
            shuffled = permute(original, blocks, rng)
            features = aggregate(frame, shuffled)
            for study in samples.study.unique():
                train = samples.study.ne(study).to_numpy()
                score, used = fit_predict(features, y, train, "Forest")
                rows.append(dict(control=name, study=study, trial=i, features=features.shape[1], used=used,
                                 fraction_changed=(shuffled != original).mean(),
                                 auc=roc_auc_score(y[~train], score)))
        print("Completed within-family controls for", name, flush=True)
    return pd.DataFrame(rows)


def matched_controls(seq, labels, families, samples, trials):
    rows = []
    y = samples.case.to_numpy()
    for fold, study in enumerate(samples.study.unique()):
        train = samples.study.ne(study).to_numpy()
        blocks = matched_blocks(seq.iloc[train], families)
        rng = np.random.default_rng(20261215 + fold)
        for i in range(1, trials+1):
            shuffled = permute(labels, blocks, rng)
            features = aggregate(seq, shuffled)
            score, used = fit_predict(features, y, train, "Forest")
            rows.append(dict(study=study, trial=i, features=features.shape[1], used=used,
                             fraction_changed=(shuffled != labels).mean(), auc=roc_auc_score(y[~train], score)))
        print("Completed controls for", study, flush=True)
    return pd.DataFrame(rows)


def evaluate(x, samples, mapping, annotations, out, trials=50):
    out.mkdir(exist_ok=True, parents=True)
    frames, labels, families = represent(x, samples, mapping)
    if annotations is not None:
        breadth, gain = lineage_breadth(mapping, annotations)
        breadth.to_csv(out/"lineages.csv", index=False)
        gain.to_csv(out/"gain.csv", index=False)
    metrics = compare(frames, samples)
    metrics.to_csv(out/"metrics.csv", index=False)
    print(metrics.pivot_table(index=["model", "level"], columns="study", values="auc"), flush=True)
    controls = matched_controls(frames["MMseqs2"], labels, families, samples, trials)
    controls.to_csv(out/"controls.csv", index=False)
    within_family_controls(frames, mapping, labels, families, samples, trials).to_csv(
        out/"within_family.csv", index=False)


def load_tables(path):
    def read(name, key):
        # Reject duplicate abundance columns before pandas renames them.
        import csv
        with (path/name).open(encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f))
        require(len(header) == len(set(header)), "Duplicate CSV column")
        table = pd.read_csv(path/name, dtype={key: str}).set_index(key, verify_integrity=True)
        require(not table.index.hasnans, "Missing input key")
        return table
    x = read("abundance.csv", "sample")
    samples = read("samples.csv", "sample")
    mapping = read("mapping.csv", "feature")
    require(set(x.index) == set(samples.index) and set(x.columns) == set(mapping.index), "Inconsistent keys")
    tax = path/"lineages.csv"
    return x, samples.loc[x.index], mapping.loc[x.columns], pd.read_csv(tax, dtype={"feature": str}) if tax.exists() else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()
    require(args.trials > 0, "At least one control is required")
    evaluate(*load_tables(args.inputs), args.out, args.trials)
