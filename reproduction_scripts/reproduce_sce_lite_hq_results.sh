# This script reproduces the results of the SCE-LITE-HQ paper (https://arxiv.org/abs/2603.17048),
# "SCE-LITE-HQ: Smooth visual counterfactual explanations with generative foundation models" (TMLR).
# The batch sizes are for a GPU with 80gb VRAM.
# Stable Diffusion 3 needs a Hugging Face token. PathLDM needs the PLIP weights
# (peal/dependencies/plip_imagenet_finetune, or set $PEAL_PLIP_DIR).
# The scores in the paper were computed on NVIDIA H100 GPUs.

python preflight.py --script "$0" --quiet || \
    echo "^ these lines will fail; the rest of the script still runs"

C="<PEAL_BASE>/configs/sce_lite_hq/adaptors"
S=reproduction_scripts/sce_lite_hq
R=$PEAL_RUNS/sce_lite_hq
J=$R/judges
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# ---------------------------------------------------------------------------
# Table 1
python run_cfkd.py --config "$C/blond_male_sce_lite_hq.yaml"
python run_cfkd.py --config "$C/camelyon17_sce_lite_hq.yaml"
python run_cfkd.py --config "$C/copyright_sce_lite_hq.yaml"
for task in blond_male camelyon17 copyright; do
  for method in ace dime fastdime sce; do
    python run_cfkd.py --config "$C/baselines/${task}_${method}.yaml"
  done
done

# ---------------------------------------------------------------------------
# ablation (Blond-Male)
for arm in no_smoothing no_phase1 no_phase2 fastdime_sd3; do
  python run_cfkd.py --config "$C/blond_male_ablation_${arm}.yaml"
done
python run_cfkd.py --config "$C/blond_male_reconstruction_control.yaml"

# ---------------------------------------------------------------------------
# sensitivity sweep (Blond-Male)
for point in lr0.05 lr0.2 tau0.2 tau0.4 sigma0.2 sigma0.4 lambda0.0005 lambda0.002; do
  python run_cfkd.py --config "$C/blond_male_sweep_${point}.yaml"
done

# ---------------------------------------------------------------------------
# Camelyon17 seeds and N sweep
for seed in 1 2 3; do
  python run_cfkd.py --config "$C/camelyon17_seed${seed}.yaml"
  python run_cfkd.py --config "$C/baselines/camelyon17_fastdime_seed${seed}.yaml"
  python run_cfkd.py --config "$C/camelyon17_nsweep_N8_seed${seed}.yaml"
done
for N in 2 16; do
  for seed in 0 1 2 3; do
    python run_cfkd.py --config "$C/camelyon17_nsweep_N${N}_seed${seed}.yaml"
  done
done

# ---------------------------------------------------------------------------
# judges and scores
python $S/train_judge.py --run $R/blond_male --out $J/blond --seed 0 --deterministic
python $S/train_judge.py --run $R/copyright --out $J/copyright --seed 0 --deterministic
python $S/train_judge.py --run $R/camelyon17 --out $J/camelyon17_seed0 --seed 0 --deterministic
for seed in 1 2 3; do
  python $S/train_judge.py --run $R/camelyon17_seed${seed} --out $J/camelyon17_seed${seed} --seed 0 --deterministic
done
for run in $R/blond_male* $R/baselines/blond_male_*; do
  python $S/score_with_judge.py --run $run --judge $J/blond --work $R/scores/mirrors --out $R/scores/$(basename $run).json
done
for run in $R/copyright $R/baselines/copyright_*; do
  python $S/score_with_judge.py --run $run --judge $J/copyright --work $R/scores/mirrors --out $R/scores/$(basename $run).json
done
for run in $R/camelyon17 $R/camelyon17_* $R/baselines/camelyon17_*; do
  seed=$(basename $run | grep -o "seed[0-9]$" || echo seed0)
  python $S/score_with_judge.py --run $run --judge $J/camelyon17_${seed} --work $R/scores/mirrors --out $R/scores/$(basename $run).json
done

# ---------------------------------------------------------------------------
# judge sensitivity (Camelyon17)
python $S/train_judge.py --run $R/camelyon17 --out $J/sensitivity_s0_prime --seed 0 --deterministic
python $S/train_judge.py --run $R/camelyon17 --out $J/sensitivity_A
python $S/train_judge.py --run $R/camelyon17 --out $J/sensitivity_B
python $S/judge_sensitivity.py --out $R/scores/judge_sensitivity.json \
  --runs ACE=$R/baselines/camelyon17_ace DiME=$R/baselines/camelyon17_dime \
         FastDiME=$R/baselines/camelyon17_fastdime SCE=$R/baselines/camelyon17_sce SCE-LITE-HQ=$R/camelyon17 \
  --judges s0=$J/camelyon17_seed0 s0_prime=$J/sensitivity_s0_prime A=$J/sensitivity_A B=$J/sensitivity_B

# ---------------------------------------------------------------------------
# cost
for config in baselines/blond_male_ace baselines/blond_male_dime baselines/blond_male_fastdime \
              baselines/blond_male_sce blond_male_sce_lite_hq camelyon17_sce_lite_hq; do
  python $S/benchmark_counterfactual_generation.py --configs "$C/$config.yaml" \
    --output-dir $R/benchmark/$(basename $config) --sweep-batch-size --images-per-batch-size 8
done
