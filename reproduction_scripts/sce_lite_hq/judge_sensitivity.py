"""Agreement between judges, and NA/NAFR per judge, on Camelyon17.

Usage:
    python judge_sensitivity.py --out <result.json> \
        --runs ACE=<run> DiME=<run> FastDiME=<run> SCE=<run> SCE-LITE-HQ=<run> \
        --judges s0=<judge_dir> s0_prime=<judge_dir> A=<judge_dir> B=<judge_dir>
"""

import argparse
import csv
import itertools
import json
import os
import random

import numpy as np
import torch
import torchvision.transforms as Tr
from PIL import Image

from peal.adaptors.counterfactual_knowledge_distillation import group_indices_by_factual


def pairs(items):
    return dict(item.split("=", 1) for item in items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument(
        "--judges",
        nargs="+",
        required=True,
        help="the first judge also gives the label files",
    )
    parser.add_argument(
        "--data", default=os.path.join(os.environ.get("PEAL_DATA", ""), "camelyon17")
    )
    args = parser.parse_args()
    runs, judge_dirs = pairs(args.runs), pairs(args.judges)
    judge_names = list(judge_dirs)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_model(path):
        return (
            torch.load(path, map_location="cpu", weights_only=False).eval().to(device)
        )

    judges = {
        k: load_model(os.path.join(d, "distilled_predictor", "model.cpl"))
        for k, d in judge_dirs.items()
    }

    def logits(model, x):
        with torch.no_grad():
            return torch.cat(
                [model(x[i : i + 64].to(device)).cpu() for i in range(0, len(x), 64)]
            )

    tf = Tr.Compose([Tr.Resize((128, 128)), Tr.ToTensor()])

    def load_images(names):
        return torch.stack(
            [
                tf(Image.open(os.path.join(args.data, "imgs", n)).convert("RGB"))
                for n in names
            ]
        )

    labels = judge_dirs[judge_names[0]]
    with open(os.path.join(labels, "1predictions.csv")) as f:
        val = list(csv.DictReader(f))
    used = set()
    for name in ("0predictions.csv", "1predictions.csv"):
        with open(os.path.join(labels, name)) as f:
            used |= {r["idx"] for r in csv.DictReader(f)}
    with open(os.path.join(args.data, "data.csv")) as f:
        rows = list(csv.DictReader(f))
    random.seed(0)
    off_rows = []
    for t, h in ((0, 1), (1, 0)):
        group = [
            r
            for r in rows
            if int(r["tumor"]) == t and int(r["hospital"]) == h and r["img"] not in used
        ]
        off_rows += random.sample(group, 300)
    sets = {
        "validation": load_images([v["idx"] for v in val]),
        "unconfounded_off_diagonal": load_images([r["img"] for r in off_rows]),
    }
    tumor_off = np.array([int(r["tumor"]) for r in off_rows])

    cf = {}
    for method, run in runs.items():
        t = np.load(os.path.join(run, "0", "validation_tracked_values.npz"))
        conf, y_target = t["y_target_end_confidence_list"], t["y_target_list"]
        best = [
            max(g, key=lambda i: conf[i])
            for g in group_indices_by_factual(t["x_list"])
            if len(g)
        ]
        cf[method] = {
            "best": np.array(best),
            "f_ok": conf[best] > 0.5,
            "y_target": y_target[best],
        }
        sets[f"cf_{method}"] = torch.from_numpy(t["x_counterfactual_list"]).float()

    preds = {
        k: {s: logits(m, x).argmax(1).numpy() for s, x in sets.items()}
        for k, m in judges.items()
    }

    result = {
        "n_images": {s: len(x) for s, x in sets.items()},
        "n_flipping_f": {m: int(c["f_ok"].sum()) for m, c in cf.items()},
        "per_judge": {},
        "pairs": {},
    }
    for k in judge_names:
        r = {
            "tumor_accuracy_off_diagonal": float(
                np.mean(preds[k]["unconfounded_off_diagonal"] == tumor_off)
            ),
            "na": {},
            "nafr": {},
        }
        for method, c in cf.items():
            ok = c["f_ok"] & (preds[k][f"cf_{method}"][c["best"]] == c["y_target"])
            r["na"][method] = 100 * float(ok.sum() / c["f_ok"].sum())
            r["nafr"][method] = 100 * float(ok.sum() / max(len(c["best"]), 200))
        result["per_judge"][k] = r

    for a, b in itertools.combinations(judge_names, 2):
        wa, wb = judges[a].state_dict(), judges[b].state_dict()
        shared = [
            n
            for n in wa
            if n in wb and wa[n].is_floating_point() and wa[n].shape == wb[n].shape
        ]
        p = {
            "max_abs_weight_diff": max(
                float((wa[n] - wb[n]).abs().max()) for n in shared
            )
        }
        p["prediction_agreement"] = {
            s: float(np.mean(preds[a][s] == preds[b][s])) for s in sets
        }
        p["flip_agreement_on_f_flipped"] = {}
        for method, c in cf.items():
            ja = (
                preds[a][f"cf_{method}"][c["best"]][c["f_ok"]]
                == c["y_target"][c["f_ok"]]
            )
            jb = (
                preds[b][f"cf_{method}"][c["best"]][c["f_ok"]]
                == c["y_target"][c["f_ok"]]
            )
            p["flip_agreement_on_f_flipped"][method] = 100 * float(np.mean(ja == jb))
        result["pairs"][f"{a}|{b}"] = p

    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    for k, v in result["per_judge"].items():
        print(
            k,
            "NA",
            {m: round(x, 2) for m, x in v["na"].items()},
            "NAFR",
            {m: round(x, 2) for m, x in v["nafr"].items()},
        )
    for k, v in result["pairs"].items():
        print(
            k,
            "agreement",
            {m: round(x, 1) for m, x in v["flip_agreement_on_f_flipped"].items()},
        )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
