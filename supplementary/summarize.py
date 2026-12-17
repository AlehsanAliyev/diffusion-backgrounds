"""Paired Oxford-IIIT Pet comparisons with a class-stratified image bootstrap."""
import argparse
import json
from pathlib import Path

import numpy as np

CONDITIONS = ("original", "pixel_brick", "pixel_grass","latent_brick", "latent_grass")


def load(directory):
    cfg = json.loads((directory/"settings.json").read_text())
    rows = {}
    for path in sorted(directory.glob("*.json")):
        if path.stem not in {"settings","run","summary"}:
            rows[path.stem] = json.loads(path.read_text())
    expected = len(cfg["labels"])*(cfg["stop_rank"]-cfg["start_rank"])
    if len(rows) != expected:
        raise ValueError(f"expected {expected} images in {directory}, found {len(rows)}")
    return cfg, rows


def bootstrap_indices(labels):
    rng = np.random.default_rng(1037)
    draws = []
    for label in np.unique(labels):
        group = np.flatnonzero(labels == label)
        draws.append(rng.choice(group,size=(4000,len(group)),replace=True))
    return np.concatenate(draws, axis=1)


def regional(rows):
    labels = np.array([r["label"] for r in rows])
    area = np.array([r["coverage"] for r in rows])
    original = [r["conditions"]["original"]["scores"] for r in rows]
    idx = bootstrap_indices(labels)

    def interval(values, draws=idx):
        values = np.asarray(values,dtype=float)
        means = values[draws].mean(axis=1)
        return dict(mean=float(values.mean()), image_bootstrap_95=np.percentile(means, [2.5, 97.5]).tolist())

    results = {}
    for name in CONDITIONS:
        records = [r["conditions"][name] for r in rows]
        scores = [r["scores"] for r in records]
        summary = {}
        for key in ("standard", "foreground", "balanced", "background"):
            pred = [s[key]["prediction"] for s in scores]
            margin = np.array([s[key]["margin"] for s in scores])
            change = margin-[s[key]["margin"] for s in original]
            flips = sum(p != ref[key]["prediction"] for p,ref in zip(pred,original))
            summary[key] = dict(correct=int((labels == pred).sum()),flips=flips,
                                margin=interval(margin),paired_margin_change=interval(change))

        fg = area*[s["foreground"]["margin"] for s in scores]
        bg = (1-area)*[s["background"]["margin"] for s in scores]
        whole = [s["standard"]["margin"] for s in scores]
        np.testing.assert_allclose(fg+bg,whole, atol=1e-7,rtol=1e-4)
        higher = []
        for score in scores:
            fg_err = np.mean(score["foreground"]["scores"])
            bg_err = np.mean(score["background"]["scores"])
            higher.append(bg_err > fg_err)
        higher = np.array(higher)
        drift = [r["prediction_change_mse"] for r in records]
        mse = {}
        for key in ("foreground", "core", "eroded", "dilated"):

            keep = [i for i,d in enumerate(drift) if key in d]
            if keep:
                draws = idx
                if len(keep) != len(rows):
                    draws = bootstrap_indices(labels[keep])
                values = [drift[i][key] for i in keep]
                mse[key] = interval(values,draws)
        shifted = []
        for d in drift:
            shifts = [d[f"random_{i}"] for i in range(8)]
            shifted.append(np.mean(shifts))
        mse["random_shifted_mean"] = interval(shifted)
        diff = []
        for d, m in zip(drift, shifted):
            diff.append(d["foreground"] - m)
        mse["foreground_minus_random"] = interval(diff)
        results[name] = dict(scores=summary,prediction_change_mse=mse,
                             foreground_latent_max_abs_change=max(r["foreground_latent_max_abs_change"] for r in records),
                             foreground_margin_contribution=interval(fg), background_margin_contribution=interval(bg),
                             background_error_higher =int(np.sum(higher)),
                             background_error_higher_and_margin_contribution_smaller=int(
                                 np.sum(higher & (np.abs(bg) < np.abs(fg)))))
    no_op = []
    for row in rows:
        if "unchanged_latent" in row["conditions"]:
            no_op.append(row["conditions"]["unchanged_latent"]["prediction_change_mse"]["foreground"])
    return dict(samples=len(rows), conditions=results, unchanged_latent_drift=no_op)


def compare_seeds(reference, cfg, rows):
    old_cfg,old = load(reference)
    for key in ("model", "revision", "source_manifest_sha256", "labels", "prompts",
                "timesteps", "trials","scheduler","backgrounds"):
        if old_cfg[key] != cfg[key]:
            raise ValueError(f"seed comparison differs in {key}")
    results = {}
    for name in CONDITIONS:
        changes = agreement = 0
        for key, row in rows.items():
            a,b = old[key]["conditions"],row["conditions"]
            first = a[name]["scores"]["standard"]
            second = b[name]["scores"]["standard"]
            changes += first["prediction"] != second["prediction"]
            x = first["margin"] - a["original"]["scores"]["standard"]["margin"]
            y = second["margin"] - b["original"]["scores"]["standard"]["margin"]
            agreement += int(np.sign(x) == np.sign(y))
        results[name] = dict(prediction_changes_across_seeds=changes, paired_margin_direction_agreement=agreement)
    return dict(seeds=[old_cfg["seed"], cfg["seed"]], ids=sorted(rows), conditions=results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize Oxford background swaps.")
    parser.add_argument("directory",type=Path)
    parser.add_argument("--reference",type=Path)
    args = parser.parse_args()
    cfg,rows = load(args.directory)
    summary = regional(list(rows.values()))
    if args.reference:
        summary["seed_comparison"] = compare_seeds(args.reference,cfg,rows)
    (args.directory/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
