"""Score the stored counterfactuals of a finished CFKD run with a given judge.

Usage:
    python score_with_judge.py --run <run_dir> --judge <judge_dir> \
        --work <scratch_dir> --out <result.json>
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch
import yaml

from peal.adaptors.counterfactual_knowledge_distillation import CFKD, CFKDConfig
from peal.global_utils import load_yaml_config, set_random_seed

LINKED = (
    "validation_tracked_values.npz",
    "validation_prestats.npz",
    "decision_boundary.npy",
    "decision_boundary_bounds.npy",
)


def jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def build_mirror(run, judge, mirror):
    if os.path.exists(mirror):
        shutil.rmtree(mirror)
    os.makedirs(os.path.join(mirror, "0"))
    for name in LINKED:
        if os.path.exists(os.path.join(run, "0", name)):
            os.symlink(os.path.join(run, "0", name), os.path.join(mirror, "0", name))
    os.symlink(os.path.abspath(judge), os.path.join(mirror, "0", "distilled_predictor"))

    tracked = np.load(os.path.join(run, "0", "validation_tracked_values.npz"))
    n_counterfactuals = len(tracked["x_counterfactual_list"])
    feedback = os.path.join(run, "0", "validation_feedback.txt")
    if os.path.exists(feedback):
        with open(feedback) as f:
            if len(f.read().split("\n")) == n_counterfactuals:
                shutil.copy2(
                    feedback, os.path.join(mirror, "0", "validation_feedback.txt")
                )

    with open(os.path.join(run, "config.yaml")) as f:
        config = yaml.safe_load(f)
    config["base_dir"] = mirror
    config["current_iteration"] = 0
    config["overwrite"] = False
    config["calculate_explainer_stats"] = True
    config["explainer"]["attempt_grouping"] = "factual"
    config["generator"]["base_path"] = os.path.join(mirror, "generator")
    with open(os.path.join(mirror, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f, sort_keys=True)
    return os.path.join(mirror, "config.yaml")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--judge", required=True, help="folder that holds distilled_predictor/model.cpl"
    )
    parser.add_argument("--work", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    mirror = os.path.join(args.work, os.path.basename(os.path.normpath(args.run)))
    config_path = build_mirror(args.run, args.judge, mirror)
    adaptor_config = load_yaml_config(config_path, CFKDConfig)
    if adaptor_config.seed is not None:
        set_random_seed(adaptor_config.seed)

    cfkd = CFKD(adaptor_config=adaptor_config)
    tracked_values, _ = cfkd.retrieve_validation_prestats(finetune_iteration=0)
    n_counterfactuals = len(tracked_values["x_counterfactual_list"])
    if not hasattr(cfkd.explainer, "counterfactuals_per_second"):
        cfkd.explainer.counterfactuals_per_second = float("nan")

    feedback = cfkd.retrieve_feedback(
        tracked_values=tracked_values, finetune_iteration=0, mode="validation"
    )
    cfkd.distilled_predictor.eval()
    if len(feedback) != n_counterfactuals:
        raise SystemExit(
            f"{len(feedback)} feedback entries for {n_counterfactuals} counterfactuals"
        )

    stats = cfkd.calculate_feedback_stats(
        tracked_values=tracked_values, feedback=feedback, finetune_iteration=0
    )
    payload = {
        "run": os.path.abspath(args.run),
        "judge": os.path.abspath(args.judge),
        "n_counterfactuals": n_counterfactuals,
        "stats": jsonable(stats),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    for key in sorted(payload["stats"]):
        print(f"  {key:<32} {payload['stats'][key]}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
