"""Descriptive, exhaustive ROI attribution of existing PNC relative-flow exports.

No model fitting, significance testing, or outcome-based checkpoint selection.
Inputs follow the PNC cross-scale analysis schema.
"""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

NAMES = [
    "SSN",
    "COTC",
    "AUD",
    "DMN",
    "MRN",
    "VN",
    "FPTC",
    "SN",
    "SUB",
    "VAN",
    "DAN",
    "VCB",
    "UNC",
]
STABLE = slice(10, 113)


def read_graph(path):
    a = np.load(path, mmap_mode="r")
    if a.shape == (264, 264, 123):
        a = a.transpose(2, 0, 1)
    assert a.shape == (123, 264, 264), (path, a.shape)
    a = np.asarray(a[STABLE], dtype=np.float64).mean(0)
    assert np.isfinite(a).all() and a.min() >= 0
    return a


def analyze(paths, output_dir):
    """paths: labels CSV and full_child/full_adult/rhip_child/rhip_adult NPYs."""
    paths = {key: Path(value) for key, value in paths.items()}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(paths["labels"])
    assert labels.roi_index.tolist() == list(range(1, 265))
    systems = labels.label_new_column.to_numpy(dtype=int) - 1
    arrays = {k: read_graph(p) for k, p in paths.items() if k != "labels"}
    node_rows, pair_rows, edge_rows = [], [], []
    for s, sn in enumerate(NAMES):
        si = np.flatnonzero(systems == s)
        for t, tn in enumerate(NAMES):
            ti = np.flatnonzero(systems == t)
            valid = si[:, None] != ti[None, :]
            n_edges = int(valid.sum())
            blocks = {
                k: np.where(valid, a[np.ix_(si, ti)], 0.0) for k, a in arrays.items()
            }
            deltas = {
                v: blocks[v + "_adult"] - blocks[v + "_child"] for v in ["full", "rhip"]
            }
            macro = {v: float(d.sum() / n_edges) for v, d in deltas.items()}
            for role, ids, axis in [("source", si, 1), ("target", ti, 0)]:
                c = {v: d.sum(axis=axis) / n_edges for v, d in deltas.items()}
                for v in c:
                    assert np.isclose(c[v].sum(), macro[v], atol=1e-14)
                record = dict(
                    source=sn,
                    target=tn,
                    role=role,
                    n_nodes=len(ids),
                    n_edges=n_edges,
                    full_delta=macro["full"],
                    rhip_delta=macro["rhip"],
                    macro_sign_agreement=bool(macro["full"] * macro["rhip"] > 0),
                    attribution_spearman=(
                        float(spearmanr(c["full"], c["rhip"]).statistic)
                        if len(ids) > 1
                        else np.nan
                    ),
                )
                for v in c:
                    sign = np.sign(macro[v])
                    aligned = np.maximum(sign * c[v], 0)
                    opposing = np.maximum(-sign * c[v], 0)
                    mass = aligned.sum()
                    shares = aligned / mass if mass else np.zeros_like(aligned)
                    rank = np.argsort(-aligned, kind="stable")
                    child = blocks[v + "_child"].sum(axis=axis)
                    adult = blocks[v + "_adult"].sum(axis=axis)
                    pc = child / child.sum()
                    pa = adult / adult.sum()
                    record.update(
                        {
                            v + "_aligned_nodes": int((aligned > 0).sum()),
                            v + "_opposing_nodes": int((opposing > 0).sum()),
                            v
                            + "_cancellation": (
                                float(opposing.sum() / mass) if mass else np.nan
                            ),
                            v + "_top3_share": float(shares[rank[:3]].sum()),
                            v
                            + "_n50": int(
                                np.searchsorted(np.cumsum(shares[rank]), 0.5) + 1
                            ),
                            v
                            + "_effective_nodes": (
                                float(1 / (shares @ shares)) if mass else np.nan
                            ),
                            v + "_cohort_turnover_TV": float(abs(pc - pa).sum() / 2),
                            v + "_top_child_roi": int(ids[np.argmax(pc)] + 1),
                            v + "_top_adult_roi": int(ids[np.argmax(pa)] + 1),
                        }
                    )
                    for local, i in enumerate(ids):
                        lab = labels.iloc[i]
                        node_rows.append(
                            dict(
                                view=v,
                                source=sn,
                                target=tn,
                                role=role,
                                roi=int(i + 1),
                                name=str(lab["Unnamed: 10"]).strip("'"),
                                x=lab["Unnamed: 2"],
                                y=lab["MNI space"],
                                z=lab["Unnamed: 4"],
                                contribution=c[v][local],
                                macro_delta=macro[v],
                                aligned_share=shares[local],
                                opposing=bool(opposing[local] > 0),
                                child_flow_share=pc[local],
                                adult_flow_share=pa[local],
                            )
                        )
                pair_rows.append(record)
            for a, i in enumerate(si):
                for b, j in enumerate(ti):
                    if i != j:
                        edge_rows.append(
                            dict(
                                source=sn,
                                target=tn,
                                source_roi=int(i + 1),
                                target_roi=int(j + 1),
                                full_delta=deltas["full"][a, b],
                                rhip_delta=deltas["rhip"][a, b],
                            )
                        )
    nodes = pd.DataFrame(node_rows)
    pairs = pd.DataFrame(pair_rows)
    nodes.to_csv(output_dir / "roi_contributions.csv", index=False)
    pairs.to_csv(output_dir / "system_pair_attribution.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(
        output_dir / "edge_contrasts.csv.gz", index=False, compression="gzip"
    )
    # Full atlas and all pairs are exported; this readable ranking omits uncertain labels.
    named = pairs[
        (pairs.source != "UNC") & (pairs.target != "UNC") & (pairs.role == "source")
    ].copy()
    named["abs_rhip_delta"] = named.rhip_delta.abs()
    named.sort_values("abs_rhip_delta", ascending=False).to_csv(
        output_dir / "named_pair_ranking.csv", index=False
    )
    manifest = dict(
        protocol="existing manuscript trained-chunk v4; mean transitions 11--113; subjectwise row-normalized relative flow",
        estimand="young-adult minus child; directed system-pair mean excluding diagonal self-edges",
        contribution="sum of incident edge contrasts divided by eligible system-pair edge count; additive within each role",
        concentration="top3 and n50 of same-sign node contributions; cancellation=opposing/aligned mass",
        turnover="total variation distance between normalized nonnegative node flow shares across cohorts; not longitudinal change",
        inference="descriptive cohort-estimator attribution, not independent subject-level biological validation",
        exhaustive_pairs=169,
        source_and_target=True,
        source_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()
        },
    )
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        named.sort_values("abs_rhip_delta", ascending=False)
        .head(18)
        .to_string(index=False)
    )


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    paths = json.loads(args.manifest.read_text(encoding="utf-8"))
    paths = {k: args.manifest.parent / v for k, v in paths.items()}
    analyze(paths, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
