"""Aggregate one common abundance matrix using existing reference memberships."""
import numpy as np
import pandas as pd

LEVELS = ("UniRef100", "MMseqs2", "Foldseek", "Family")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(x, samples, mapping):
    require(x.index.equals(samples.index) and x.index.is_unique, "Sample order or identity mismatch")
    require(x.columns.equals(mapping.index) and x.columns.is_unique, "Feature order or identity mismatch")
    require(not samples[["study", "case"]].isna().any().any(), "Missing study or outcome")
    require(set(samples.case) == {0, 1} and samples.study.nunique() >= 2, "Need binary labels and two studies")
    require(samples.groupby("study").case.nunique().eq(2).all(), "Each study needs both classes")
    require(not mapping[["family", "sequence", "structure"]].isna().any().any(), "Incomplete mapping")
    require(mapping.groupby(["family", "sequence"]).structure.nunique().eq(1).all(),
            "A sequence group maps to multiple structure groups")
    require(x.shape[1] > 0 and np.isfinite(x.values).all() and (x.values >= 0).all(),
            "Invalid relative abundance")


def aggregate(x, membership):
    """Pool columns in sorted group order and check conservation for every row."""
    require(membership.index.equals(x.columns), "Membership order mismatch")
    grouped = x.T.groupby(membership, sort=True).sum().T
    np.testing.assert_allclose(grouped.sum(axis=1), x.sum(axis=1), rtol=1e-10, atol=1e-14)
    return grouped


def group_keys(mapping, col):
    # Preserve the archived family order when comparing seeded forests.
    first = ("DL-endopeptidase", "LD-carboxypeptidase", "DD-carboxypeptidase")
    order = list(first) + sorted(set(mapping.family) - set(first))
    ranks = mapping.family.map({name: i for i, name in enumerate(order)})
    return pd.Series(list(zip(ranks, mapping[col])), index=mapping.index)


def represent(x, samples, mapping):
    validate(x, samples, mapping)
    seq_key = group_keys(mapping, "sequence")
    fold_key = group_keys(mapping, "structure")
    seq = aggregate(x, seq_key)
    fold = aggregate(x, fold_key)
    groups = pd.DataFrame({"family": mapping.family, "seq": seq_key, "fold": fold_key})
    lookup = groups.drop_duplicates("seq").set_index("seq").loc[seq.columns]
    labels = pd.Series(fold.columns.get_indexer(lookup.fold), index=seq.columns)
    require(labels.min() >= 0, "No Foldseek assignment")
    np.testing.assert_allclose(aggregate(seq, labels), fold, rtol=1e-10, atol=1e-14)
    frames = dict(zip(LEVELS, [x, seq, fold, aggregate(x, mapping.family)]))
    return frames, labels, lookup.family.to_numpy()


def matched_blocks(train, families):
    """Stratify sequence groups by family and training-only abundance and prevalence."""
    strata = pd.DataFrame({"family": families, "prevalence": (train > 0).mean(axis=0),
                           "mean": train.mean(axis=0)})
    for name in ("prevalence", "mean"):
        ranks = strata.groupby("family")[name].rank(pct=True, method="average")
        strata[name] = np.minimum((ranks * 4).astype(int), 3)
    return list(strata.groupby(["family", "prevalence", "mean"]).indices.values())


def permute(labels, blocks, rng):
    shuffled = labels.to_numpy(copy=True)
    for idx in blocks:
        shuffled[idx] = rng.permutation(shuffled[idx])
    return pd.Series(shuffled, index=labels.index)


def lineage_breadth(mapping, annotations):
    """Compare reference breadth only among features with a known genus."""
    a = annotations[["feature", "genus", "phylum"]].dropna(subset=["genus"]).drop_duplicates()
    a = a.merge(mapping, left_on="feature", right_index=True, validate="many_to_one")
    require(len(a) > 0, "No genus annotations match the mapped features")
    records = []
    for level, col in zip(LEVELS[:3], ["feature", "sequence", "structure"]):
        group = a.groupby(["family", col])
        genera, phyla = group.genus.nunique(), group.phylum.nunique()
        records.append(dict(level=level, linked_features=a.feature.nunique(), groups=len(genera),
                            multi_genus=int((genera > 1).sum()), median_genera=genera.median(),
                            known_phylum=int((phyla > 0).sum()), multi_phylum=int((phyla > 1).sum())))
    # A paired question. How often does the same sequence group gain genera?
    links = a[["family", "sequence", "structure"]].drop_duplicates()
    paired = {}
    for rank in ("genus", "phylum"):
        seq = a.groupby(["family", "sequence"])[rank].nunique()
        folded = a.groupby(["family", "structure"])[rank].nunique()
        child = np.array([seq[f, s] for f, s, _ in links.itertuples(index=False, name=None)])
        parent = np.array([folded[f, t] for f, _, t in links.itertuples(index=False, name=None)])
        known = child > 0
        gain = parent[known] - child[known]
        paired[rank] = dict(groups=known.sum(), broader=(gain > 0).sum(),
                            median_gain=np.median(gain) if len(gain) else np.nan,
                            single=(child == 1).sum(),
                            single_to_multiple=((child == 1) & (parent > 1)).sum())
    return pd.DataFrame(records), pd.DataFrame.from_dict(paired, orient="index").rename_axis("rank").reset_index()
