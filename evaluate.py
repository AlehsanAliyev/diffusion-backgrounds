import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("results/public")
tables = Path("results/tables")
refs = {"imagenet9":"original","imagenetb":"origin","waterbirds":"test"}

def read(path):
    return json.loads(path.read_text())

def collect(ds):
    data = read(root/f"{ds}.json")
    labels = data["labels"]
    prompts = [f"a photo of a {label}" for label in labels]
    manifest = {r["id"]:r for r in data["rows"]}
    predictions,cost,sensitivity,terms = [], [], [], []
    for folder in sorted(root.glob(ds + "-*")):
        _,stage,seed = folder.name.split("-")
        if stage == "smoke":
            continue
        config = read(folder/ "settings.json")
        assert config["prompts"]== prompts
        expected = "test"
        if stage == "cal":
            expected = "cal"
        for key in config["ids"]:
            path = folder/(key+ ".json")
            r = read(path)
            assert r["label"]==manifest[key]["label"] and manifest[key]["split"] == expected
            y = r["label"]
            conditions = set(manifest[key][ "images"])
            if stage in ("controls", "cal"):
                conditions.add("latent_rand")
            actual =set()
            for item in r["records"]:
                actual.add((item["layer"], item["alpha"], item["control"],item["condition"]))
            planned = set()
            for layer,alpha,kind in config["configs"]:
                if layer == "base" or 0 < r["coverage"] < 1:
                    for condition in conditions:
                        planned.add((layer,alpha,kind,condition))
            assert actual == planned and len(actual) == len(r["records"]),path
            for item in r["records"]:
                info = dict(dataset=ds,stage=stage,seed=int(seed),id=key,group=r["group"],label=labels[r["label"]],condition=item["condition"],layer=item["layer"],
                            alpha=item["alpha"] , control=item["control"],coverage=r["coverage"])
                cost.append(dict(**info, seconds=item["seconds"], peak_gib=item["peak"]/2**30, calls=len(labels)*len(config["steps"]), identity_max=item.get("identity_max")))
                means = {}
                for method,values in item["scores"].items():
                    means[method] = np.mean(values, 0)
                if "fg" in means:
                    candidates =means["standard"].copy()
                    candidates[y]= np.inf
                    rival = candidates.argmin()
                    fg,bg= means["fg"],means["bg"]
                    area = r["coverage"]
                    a = area*(fg[rival] - fg[y])
                    b = (1 - area)*(bg[rival] - bg[y])
                    assert abs(a + b - candidates[rival] + means["standard"][y]) < 1e-6
                    terms.append(dict(**info,rival=labels[rival],fg_term=a,bg_term=b,
                                      fg_error=fg.mean(),bg_error=bg.mean()))
                if "fg_mse" in item:
                    for i, t in enumerate(config["steps"]):
                        sens = dict(**info,t=t,mse=item["fg_mse"][i])
                        for layer, values in item.get("features", {}).items():
                            sens[layer] = values[i]
                        sensitivity.append(sens)
                for method, vals in item["scores"].items():
                    scores = means[method]
                    pred = scores.argmin()
                    margin = np.delete(scores,y).min() - scores[y]
                    by_step = []
                    for values in vals:
                        by_step.append(str(int(np.argmin(values) == y)))
                    predictions.append(dict(**info,method=method,pred=labels[pred],
                                            correct=int(pred == y),margin=margin,
                                            by_step=" ".join(by_step)))
    return pd.DataFrame(predictions), pd.DataFrame(cost), pd.DataFrame(sensitivity), pd.DataFrame(terms)


def save(df, name):
    df.to_csv(tables/(name + ".csv"),index=False,float_format="%.9g")


def compare(df):
    rows = []
    keys = ["dataset", "stage", "seed", "condition", "layer", "alpha", "control", "method"]
    mask = (df.layer == "base") & (df.method == "standard")
    base = df[mask]
    for values, g in df.groupby(keys):
        info = dict(zip(keys,values))
        ds = info["dataset"]
        g = g.set_index("id")
        mask = (base.dataset == ds) & (base.seed == info["seed"])
        same = base[mask]
        reference_stage = info["stage"]
        if reference_stage == "transfer":
            reference_stage = "base"
        mask = (same.condition == info["condition"]) & (same.stage == reference_stage)
        same = same[mask].set_index("id")
        group_acc = g.groupby("group").correct.mean()
        row = dict(**info,n=len(g),accuracy=g.correct.mean(),margin=g.margin.mean(),
                   worst_group=group_acc.min())
        rng = np.random.default_rng(6109)
        idx = rng.integers(len(g),size=(2000,len(g)))
        means = g.correct.to_numpy()[idx].mean(1)
        row["lo"],row["hi"] = np.quantile(means,[.025,.975])
        if info["stage"] != "cal" and len(same):
            matched = same.loc[g.index].correct
            diff = g.correct - matched
            row.update(corrected=(diff > 0).sum(),introduced=(diff < 0).sum(),
                       matched_standard=matched.mean(),gain=diff.mean())
            means = diff.to_numpy()[idx].mean(1)
            row["gain_lo"],row["gain_hi"] = np.quantile(means,[.025,.975])
        rows.append(row)
    return pd.DataFrame(rows)


def paired(df):
    results = []
    keys = ["dataset","stage","seed","layer","alpha","control","method"]
    for values, g in df.groupby(keys):
        info = dict(zip(keys,values))
        ref = refs[info["dataset"]]
        pred = g.pivot(index="id",columns="condition",values="pred")
        acc = g.pivot(index="id",columns="condition",values="correct")
        for c in pred:
            if c== ref:
                continue
            bg_gap = None
            if c== "mixed_rand":
                bg_gap = (acc.mixed_same - acc.mixed_rand).mean()
            results.append(dict(**info, condition=c, n=len(pred), flip=(pred[c] != pred[ref]).mean(),
                                original=acc[ref].mean(),accuracy=acc[c].mean(),
                                gap=(acc[ref] - acc[c]).mean(),
                                bg_gap=bg_gap))
    return pd.DataFrame(results)


def pooled_scores():
    folders = [root/f"imagenet9-base-{seed}" for seed in (42,44)]
    if not all(f.exists() for f in folders):
        return
    configs = []
    for folder in folders:
        configs.append(read(folder/"settings.json"))
    for field in ["ids", "prompts", "steps", "revision", "manifest_sha256"]:
        assert configs[0][field] == configs[1][field]
    rows =[]
    for key in configs[0]["ids"]:
        first = read(folders[0]/(key + ".json"))
        second = read(folders[1]/(key + ".json"))
        for a, b in zip(first["records"], second["records"], strict=True):
            assert a["condition"] == b["condition"]
            for method, values in a["scores"].items():
                scores = np.mean([values,b["scores"][method]],axis=(0,1))
                pred = scores.argmin()
                rows.append(dict(id=key,condition=a["condition"],method=method,
                                 pred=pred,correct=int(pred == first["label"])))
    df = pd.DataFrame(rows)
    save(df,"pooled_predictions")
    pooled= df.groupby(["condition","method"]).correct.mean()
    pooled= pooled.unstack().reset_index()
    save(pooled,"pooled")


def main():
    predictions,timings,sensitivity,margins = [],[],[],[]
    for ds in refs:
        df,cost,sens,terms = collect(ds)
        predictions.append(df)
        timings.append(cost)
        sensitivity.append(sens)
        margins.append(terms)
    df =pd.concat(predictions,ignore_index=True)
    cost =pd.concat(timings,ignore_index=True)
    sens = pd.concat(sensitivity,ignore_index=True)
    terms = pd.concat(margins,ignore_index=True)
    save(terms,"margin_terms")
    save(df,"predictions")
    save(cost,"timings")

    save(sens,"sensitivity")
    keys = ["dataset","stage","seed","layer","alpha","control"]
    runtime = cost.groupby(keys)

    runtime = runtime.agg(seconds=("seconds","sum"),peak_gib=("peak_gib","max"),
                          samples=("calls","sum"),max_identity=("identity_max","max"))
    runtime = runtime.reset_index()
    runtime["samples_per_sec"] = runtime.samples/runtime.seconds
    save(runtime,"runtime")
    summary = compare(df)
    save(summary,"main")
    save(paired(df),"paired")
    for name in ["group", "label"]:
        idx = keys + ["condition","method",name]
        groups = df.groupby(idx).correct.agg(["size","mean"])
        save(groups.reset_index(),name)
    mask = (df.stage == "base") & (df.seed == 42) & (df.method == "standard")
    held = df[mask]
    steps = held.by_step.str.split(expand=True).astype(int)
    steps.columns = read(root/(held.dataset.iloc[0] + "-base-42")/"settings.json")["steps"]
    timestep_scores = steps.groupby([held.dataset,held.condition]).mean()
    save(timestep_scores.reset_index(),"timesteps")
    held = held.assign(mask_ok=(held.coverage > 0) & (held.coverage < 1))
    datasets = held.groupby("dataset").agg(identities=("id", "nunique"), images=("id", "size"),
         classes=("label","nunique"),conditions=("condition","nunique"),
         mask_eligible=("mask_ok","sum"))
    
    save(datasets.reset_index(),"datasets")
    mask =(df.seed == 42) & df.stage.isin(["base","transfer"])
    mask = mask & (df.coverage> 0) &(df.coverage <1)
    eligible = df[mask]
    save(compare(eligible), "matched")
    overview = eligible.pivot_table(index=["dataset", "condition"], columns=["layer", "method"], values="correct")
    overview.columns = ["_".join(pair) for pair in overview.columns]
    overview = (100*overview).round(1)
    save(overview.reset_index(), "overview_percent")
    pooled_scores()
    mask = (df.dataset == "imagenet9") & df.stage.isin(["base","transfer"])
    repeat = df[mask]
    index = ["id","condition", "layer","method", "alpha"]
    wide = repeat.pivot(index=index,columns="seed", values="pred")
    comparisons = []
    for seed in wide.columns:
        if seed ==42:
            continue
        pair=wide[[42, seed]].dropna().copy()
        pair.columns= ["primary","repeat"]
        pair["seed"]= seed
        pair["disagree"] = pair.primary != pair["repeat"]
        comparisons.append(pair.reset_index())
    if comparisons:
        save(pd.concat(comparisons), "seeds")
    if len(sens):
        idx = keys + ["condition", "t"]
        mechanisms = sens.groupby(idx)[["mse","early", "middle","late"]].mean()
        save(mechanisms.reset_index(),"mechanisms")

def select_config():
    folder = root/"imagenet9-cal-42"
    cal = [r for r in read(root/"imagenet9.json")["rows"] if r["split"] == "cal"]
    assert len(cal) == 9
    groups = {}
    for row in cal:
        r = read(folder/(row["id"] + ".json"))
        for item in r["records"]:
            if item["condition"] == "latent_rand":
                continue
            score = np.mean(item["scores"]["standard"],axis=0)
            y = row["label"]
            margin = np.delete(score,y).min() - score[y]
            key = (item["layer"],item["alpha"])
            if key not in groups:
                groups[key] = []
            groups[key].append((score.argmin() == y,margin))

    table = []
    for (layer,alpha), values in groups.items():
        assert len(values) == 27
        acc,margin =np.mean(values,axis=0)
        table.append(dict(layer=layer,alpha=alpha,accuracy=acc ,margin=margin))
    selected = []
    for family in [["early","middle", "late"], ["attention"]]:
        best = None
        for row in table:
            if row["layer"] not in family or row["alpha"]>= 1:
                continue
            rank = (row["accuracy"],row["margin"],row["alpha"])
            if best is None or rank > best_rank:
                best, best_rank = row,rank
        if best is None:
            raise ValueError(f"no calibration settings for {family}")
        selected.append([best["layer"], best["alpha"]])
    print(selected)
    (root/"selection.json").write_text(json.dumps(dict(selected=selected, calibration=table), indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--select",action= "store_true",help = "Select settings using calibration only.")
    args = parser.parse_args()
    if args.select:
        select_config()
    else:
        tables.mkdir(exist_ok =True)
        main()
