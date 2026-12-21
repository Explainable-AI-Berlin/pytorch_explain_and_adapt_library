"""Train the NA/NAFR judge of a finished CFKD run, with a fixed seed.

Usage:
    python train_judge.py --run <run_dir> --out <judge_dir> --seed 0 --deterministic
"""

import argparse
import os
import shutil

import torch

from peal.adaptors.counterfactual_knowledge_distillation import CFKDConfig
from peal.data.dataloaders import create_dataloaders_from_datasource
from peal.global_utils import load_yaml_config
from peal.training.trainers import distill_predictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--seed", type=int, default=None, help="omit to train without a fixed seed"
    )
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    if os.path.exists(os.path.join(args.out, "distilled_predictor", "model.cpl")):
        raise SystemExit(f"{args.out} already holds a judge")

    adaptor_config = load_yaml_config(os.path.join(args.run, "config.yaml"), CFKDConfig)
    adaptor_config.training.val_batch_size = adaptor_config.batch_size
    train_dataloader, val_dataloader, _ = create_dataloaders_from_datasource(
        config=adaptor_config, test_config=adaptor_config.test_data
    )

    os.makedirs(args.out, exist_ok=True)
    for name in ("0predictions.csv", "1predictions.csv"):
        shutil.copy2(os.path.join(args.run, "0", "distilled_predictor", name), args.out)

    student = torch.load(adaptor_config.student, map_location="cpu", weights_only=False)
    student.eval()

    distill_predictor(
        "<PEAL_BASE>/configs/sce_experiments/predictors/simple_distillation.yaml",
        args.out,
        student,
        [train_dataloader.dataset, val_dataloader.dataset],
        replace_with_activation="leakysoftplus",
        tracking_level=adaptor_config.tracking_level,
        seed=args.seed,
        deterministic=args.deterministic,
    )
    print("judge written to", args.out, flush=True)


if __name__ == "__main__":
    main()
