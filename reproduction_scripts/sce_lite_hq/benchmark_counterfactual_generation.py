#!/usr/bin/env python3
"""
Benchmark script to compare compute time and resources for generating counterfactuals
across different explainability methods (SCE, FastDiME, DiME, ACE, LRP, etc.)
"""

import gc
import os
import subprocess
import threading
import time
import torch
import argparse
import numpy as np
import pandas as pd
import psutil
import platform
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel

from peal.global_utils import load_yaml_config
from peal.explainers.counterfactual_explainer import CounterfactualExplainer
from peal.architectures.predictors import get_predictor
from peal.generators.generator_factory import get_generator
from peal.data.dataset_factory import get_datasets
from peal.adaptors.counterfactual_knowledge_distillation import CFKDConfig
from peal.data.dataloaders import (
    DataStack,
    DataloaderMixer,
    create_dataloaders_from_datasource,
    WeightedDataloaderList,
)


class GpuMemoryPoller:
    """Polls nvidia-smi for the used memory of the visible GPU."""

    def __init__(self, interval=0.2):
        self.interval = interval
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        self.gpu = visible or "0"
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = None

    def read(self):
        try:
            out = (
                subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                        "-i",
                        self.gpu,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                .stdout.strip()
                .splitlines()
            )
            return float(out[0])
        except Exception:
            return float("nan")

    def _loop(self):
        while not self._stop.is_set():
            value = self.read()
            if value == value:
                self.peak = max(self.peak, value)
            time.sleep(self.interval)

    def start(self):
        self.peak = 0.0
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return self.peak


def is_oom(error):
    if isinstance(error, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    return "out of memory" in str(error).lower()


class BenchmarkMetrics(BaseModel):
    """Metrics collected during benchmark"""

    method_name: str
    config_path: str
    timestamp: str
    total_time: float
    time_per_sample: float

    gpu_memory_peak: float
    gpu_memory_allocated: float
    cpu_memory_peak: float

    num_samples: int
    success_rate: float
    failed_samples: int
    avg_gradient_steps: float
    avg_confidence: float

    avg_l2_distance: float
    avg_lpips_distance: Optional[float] = None

    gpu_name: str
    torch_version: str
    cuda_version: str
    python_version: str

    batch_size: int = 4
    num_images: int = 0
    time_per_image: float = 0.0
    gpu_memory_reserved_peak: float = 0.0
    gpu_memory_device_peak: float = 0.0
    upfront_time: float = 0.0
    status: str = "ok"  # ok | oom | error

    error_occurred: bool = False
    error_message: Optional[str] = None


class CounterfactualBenchmark:
    """Benchmark counterfactual generation across different methods"""

    def __init__(
        self,
        config_paths: List[str],
        num_samples: int = 20,
        output_dir: str = "./benchmark_results",
        device: str = "cuda",
        sweep: bool = False,
        batch_sizes: Optional[List[int]] = None,
        images_per_batch_size: int = 8,
        max_batch_size: int = 1024,
    ):
        """Args: config_paths: List of paths to YAML config files for different methods num_samples: Number of samples to generate counterfactuals for output_dir: Directory to save benchmark results device: Device to run on ('cuda' or 'cpu')"""
        self.config_paths = config_paths
        self.num_samples = num_samples
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.results: List[BenchmarkMetrics] = []
        self.process = psutil.Process()
        self.sweep = sweep
        self.batch_sizes = batch_sizes
        self.images_per_batch_size = images_per_batch_size
        self.max_batch_size = max_batch_size

    def get_system_info(self) -> Dict[str, str]:
        """Collect system information"""
        info = {
            "gpu_name": "N/A",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
            "python_version": platform.python_version(),
            "node": platform.node(),
        }

        if self.device == "cuda" and torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)

        return info

    def benchmark_method(self, config_path: str) -> Optional[BenchmarkMetrics]:
        """Benchmark a single counterfactual generation method"""
        print(f"\n{'='*80}")
        print(f"Benchmarking: {config_path}")
        print(f"{'='*80}\n")

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        system_info = self.get_system_info()
        error_occurred = False
        error_message = None

        try:
            try:
                config = load_yaml_config(config_path, CFKDConfig)
                method_name = config.explainer.explainer_type
                if (
                    method_name == "ACE"
                    and hasattr(config.explainer, "method")
                    and config.explainer.method
                ):
                    method_name = (
                        config.explainer.method
                        if "ace" not in config.base_dir.lower().split("/")[-1]
                        else method_name
                    )
                elif (
                    method_name == "SCE"
                    and hasattr(config, "base_dir")
                    and "lite" in config.base_dir.lower()
                ):
                    method_name = "SCE_LITE"

                is_cfkd_config = True
            except Exception:
                config = load_yaml_config(config_path)
                method_name = (
                    config.explainer_type
                    if hasattr(config, "explainer_type")
                    else "Unknown"
                )
                is_cfkd_config = False

            print("Loading predictor...")
            if is_cfkd_config:
                predictor, predictor_config = get_predictor(config.student)
            else:
                predictor, predictor_config = get_predictor(config.predictor_path)
            predictor = predictor.to(self.device)
            predictor.eval()

            print("Loading generator...")
            if is_cfkd_config:
                generator = get_generator(config.generator)
            else:
                generator = get_generator(config.generator)

            print("Loading datasets...")
            data_config = config.data if is_cfkd_config else config.data
            test_config = (
                config.test_data
                if (is_cfkd_config and hasattr(config, "test_data"))
                else None
            )

            (
                train_dataloader,
                val_dataloader,
                test_dataloader,
            ) = create_dataloaders_from_datasource(
                datasource=None,
                config=config,
                test_config=test_config,
                enable_hints=False,
            )

            dataloader_mixer = DataloaderMixer(config.training, train_dataloader)
            joint_validation_dataloader = WeightedDataloaderList([val_dataloader])

            output_size = (
                config.task.output_channels
                if is_cfkd_config
                and config.task
                and hasattr(config.task, "output_channels")
                and config.task.output_channels is not None
                else (
                    data_config.output_size[0]
                    if hasattr(data_config, "output_size")
                    else 2
                )
            )
            datastack = DataStack(
                dataloader_mixer,
                output_size,
                transform=val_dataloader.dataset.transform,
            )

            print("Initializing explainer...")
            explainer_config = config.explainer if is_cfkd_config else config

            if hasattr(explainer_config, "diffusion_steps"):
                print(
                    f"  Explainer diffusion_steps: {explainer_config.diffusion_steps}"
                )
            if hasattr(generator, "diffusion_model") and hasattr(
                generator.diffusion_model, "num_timesteps"
            ):
                print(
                    f"  Generator num_timesteps: {generator.diffusion_model.num_timesteps}"
                )

            explainer = CounterfactualExplainer(
                explainer_config=explainer_config,
                predictor=predictor,
                generator=generator,
                datasource=[dataloader_mixer, joint_validation_dataloader],
                tracking_level=(0),
            )

            if self.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            self.process.memory_info()

            batch_size = min(4, self.num_samples)
            num_batches = (self.num_samples + batch_size - 1) // batch_size

            total_time = 0.0
            successful_samples = 0
            failed_samples = 0
            total_gradient_steps = 0
            total_confidence = 0.0
            total_l2_distance = 0.0
            samples_processed = 0
            cpu_memory_peak = 0.0

            datastack.reset()
            logits_to_prediction = lambda logits: logits.argmax(-1)

            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                current_batch_size = batch_size

                x_batch = []
                y_source_batch = []
                y_target_batch = []
                y_batch = []
                y_target_start_confidence_batch = []
                hint_batch = []

                sample_idx = 0
                cm_idx = 0

                while sample_idx < current_batch_size:
                    y_source = int(cm_idx / output_size) % output_size
                    y_target = int(cm_idx % output_size)

                    while y_source == y_target:
                        cm_idx = (cm_idx + 1) % (output_size**2)
                        y_source = int(cm_idx / output_size) % output_size
                        y_target = int(cm_idx % output_size)

                    if y_source >= output_size or y_target >= output_size:
                        print(
                            f"Warning: Invalid class indices y_source={y_source}, y_target={y_target}, output_size={output_size}"
                        )
                        cm_idx = (cm_idx + 1) % (output_size**2)
                        continue

                    cm_idx = (cm_idx + 1) % (output_size**2)

                    try:
                        x, y = datastack.pop(int(y_source))
                    except (StopIteration, IndexError, RuntimeError) as e:
                        print(
                            f"  Datastack exhausted at sample {sample_idx}/{current_batch_size}: {type(e).__name__}"
                        )
                        print(f"  Total samples collected so far: {samples_processed}")
                        break
                    except Exception as e:
                        print(
                            f"  Unexpected error in datastack.pop: {type(e).__name__}: {e}"
                        )
                        break

                    if isinstance(y, (list, tuple)):
                        y = y[0]

                    logits = (
                        predictor(x.to(self.device).unsqueeze(0))
                        .squeeze(0)
                        .detach()
                        .cpu()
                    )

                    if logits.shape[-1] != output_size:
                        print(
                            f"Warning: Logits shape {logits.shape} doesn't match output_size {output_size}. Skipping sample."
                        )
                        break

                    if y_target >= logits.shape[-1]:
                        print(
                            f"Error: y_target={y_target} >= logits.shape[-1]={logits.shape[-1]}"
                        )
                        cm_idx = (cm_idx + 1) % (output_size**2)
                        continue

                    temperature = (
                        explainer_config.temperature
                        if hasattr(explainer_config, "temperature")
                        else 1.0
                    )
                    y_target_start_confidence = torch.nn.Softmax(dim=-1)(
                        logits / temperature
                    )[y_target]
                    prediction = logits_to_prediction(logits)

                    if prediction == y == y_source:
                        x_batch.append(x)
                        y_source_batch.append(y_source)
                        y_target_batch.append(torch.tensor(y_target))
                        y_batch.append(y)
                        y_target_start_confidence_batch.append(
                            y_target_start_confidence
                        )
                        hint_batch.append(torch.zeros_like(x))
                        sample_idx += 1

                if len(x_batch) == 0:
                    print(
                        f"  No samples collected in batch {batch_idx + 1}. Stopping benchmark."
                    )
                    break

                batch = {
                    "x_list": torch.stack(x_batch),
                    "y_list": y_batch,
                    "y_target_list": torch.stack(y_target_batch),
                    "y_source_list": y_source_batch,
                    "y_target_start_confidence_list": y_target_start_confidence_batch,
                    "hint_list": hint_batch,
                    "idx_list": [0] * len(x_batch),
                }

                start_time = time.time()

                if self.device == "cuda":
                    torch.cuda.synchronize()

                collage_base_path = str(self.output_dir / method_name / "collages")
                Path(collage_base_path).mkdir(parents=True, exist_ok=True)

                try:
                    result = explainer.explain_batch(
                        batch=batch,
                        base_path=collage_base_path,
                        start_idx=start_idx,
                        mode="Benchmark",
                    )
                except RuntimeError as e:
                    if "CUDA" in str(e) and "assert" in str(e):
                        print(
                            f"\n⚠️  CUDA assertion error in explain_batch - likely timestep out of bounds"
                        )
                        print(
                            f"   This often means diffusion_steps in config doesn't match generator's num_timesteps"
                        )
                        print(f"   Skipping remaining batches for {method_name}")
                        raise
                    else:
                        raise

                if self.device == "cuda":
                    torch.cuda.synchronize()

                batch_time = time.time() - start_time
                total_time += batch_time

                mem_info = self.process.memory_info()
                cpu_memory_peak = max(cpu_memory_peak, mem_info.rss / 1024**2)

                if isinstance(result, dict):
                    if "y_target_end_confidence_list" in result:
                        confidences = result["y_target_end_confidence_list"]
                        if isinstance(confidences, list):
                            conf_values = [
                                c.item() if isinstance(c, torch.Tensor) else c
                                for c in confidences
                            ]
                        else:
                            conf_values = (
                                confidences.cpu().numpy()
                                if isinstance(confidences, torch.Tensor)
                                else confidences
                            )

                        successful_samples += sum(c >= 0.5 for c in conf_values)
                        total_confidence += sum(conf_values)
                        failed_samples += sum(c < 0.5 for c in conf_values)

                    if "x_counterfactual_list" in result:
                        x_counterfactuals = result["x_counterfactual_list"]
                        if isinstance(x_counterfactuals, list):
                            num_cf = len(x_counterfactuals)
                            samples_processed += num_cf
                        else:
                            num_cf = x_counterfactuals.shape[0]
                            samples_processed += num_cf

                    if hasattr(explainer_config, "gradient_steps"):
                        total_gradient_steps += explainer_config.gradient_steps * len(
                            x_batch
                        )

                    if "x_counterfactual_list" in result and "x_list" in result:
                        x_orig = result["x_list"]
                        x_cf = result["x_counterfactual_list"]

                        if isinstance(x_cf, list):
                            x_cf = torch.stack(x_cf)
                        if isinstance(x_orig, list):
                            x_orig = torch.stack(x_orig)

                        with torch.no_grad():
                            l2_dist = torch.norm(
                                x_orig.flatten(1) - x_cf.flatten(1), dim=1
                            )
                            total_l2_distance += l2_dist.sum().item()
                else:
                    samples_processed += len(x_batch)

            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
                gpu_memory_peak = torch.cuda.max_memory_allocated(0) / 1024**2
                gpu_memory_allocated = torch.cuda.memory_allocated(0) / 1024**2
            else:
                gpu_memory_peak = 0.0
                gpu_memory_allocated = 0.0
                print(f"   - Datastack was exhausted before collecting enough samples")

            time_per_sample = total_time / max(samples_processed, 1)
            success_rate = (successful_samples / max(samples_processed, 1)) * 100
            avg_gradient_steps = total_gradient_steps / max(samples_processed, 1)
            avg_confidence = total_confidence / max(samples_processed, 1)
            avg_l2_distance = total_l2_distance / max(samples_processed, 1)

            metrics = BenchmarkMetrics(
                method_name=method_name,
                config_path=config_path,
                timestamp=timestamp,
                total_time=total_time,
                time_per_sample=time_per_sample,
                gpu_memory_peak=gpu_memory_peak,
                gpu_memory_allocated=gpu_memory_allocated,
                cpu_memory_peak=cpu_memory_peak,
                num_samples=samples_processed,
                success_rate=success_rate,
                failed_samples=failed_samples,
                avg_gradient_steps=avg_gradient_steps,
                avg_confidence=avg_confidence,
                avg_l2_distance=avg_l2_distance,
                **system_info,
                error_occurred=error_occurred,
                error_message=error_message,
            )

            print(f"\n{method_name} Results:")
            print(f"  Total time: {total_time:.2f}s")
            print(f"  Time per sample: {time_per_sample:.4f}s")
            print(f"  GPU memory peak: {gpu_memory_peak:.2f} MB")
            print(f"  CPU memory peak: {cpu_memory_peak:.2f} MB")
            print(f"  Success rate: {success_rate:.2f}%")
            print(f"  Avg target confidence: {avg_confidence:.4f}")
            print(f"  Avg L2 distance: {avg_l2_distance:.4f}")

            del predictor, generator, explainer
            if self.device == "cuda":
                torch.cuda.empty_cache()

            return metrics

        except Exception as e:
            error_occurred = True
            error_message = str(e)

            print(f"\n{'!'*80}")
            print(f"ERROR in {config_path}: {error_message}")

            if "CUDA" in error_message:
                print("\n💡 CUDA ERROR DETECTED:")
                print("   To get a detailed stacktrace, run with:")
                print("   export CUDA_LAUNCH_BLOCKING=1")
                print("   export TORCH_USE_CUDA_DSA=1")
                print("   Then re-run the benchmark.")

                if (
                    "_extract_into_tensor" in str(e)
                    or "timesteps" in error_message.lower()
                ):
                    print("\n💡 TIMESTEP ERROR LIKELY CAUSE:")
                    print("   The diffusion model timesteps are out of bounds.")
                    print("   Check your config:")
                    print(
                        "   - explainer.diffusion_steps should match generator's training steps"
                    )
                    print("   - For ACE/FastDiME: typically 1000 steps")
                    print(
                        "   - For SCE with respacing: check timestep_respacing parameter"
                    )

            print(f"{'!'*80}\n")

            import traceback

            traceback.print_exc()

            metrics = BenchmarkMetrics(
                method_name=method_name if "method_name" in locals() else "Unknown",
                config_path=config_path,
                timestamp=timestamp,
                total_time=0.0,
                time_per_sample=0.0,
                gpu_memory_peak=0.0,
                gpu_memory_allocated=0.0,
                cpu_memory_peak=0.0,
                num_samples=0,
                success_rate=0.0,
                failed_samples=0,
                avg_gradient_steps=0.0,
                avg_confidence=0.0,
                avg_l2_distance=0.0,
                **system_info,
                error_occurred=True,
                error_message=error_message,
            )

            if self.device == "cuda":
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    print("Warning: Could not clear CUDA cache after error")

            return metrics

    def _redirect_outputs(self, config, method_tag):
        """Point every path the run may write to into the benchmark folder."""
        out = self.output_dir / method_tag
        out.mkdir(parents=True, exist_ok=True)
        if hasattr(config, "base_dir"):
            config.base_dir = str(out / "base_dir")
        if hasattr(config, "explainer") and hasattr(
            config.explainer, "explanations_dir"
        ):
            config.explainer.explanations_dir = str(out / "explanations")
        gen = getattr(config, "generator", None)
        if gen is not None and getattr(gen, "generator_type", None) in (
            "DiffusionGenerator",
            "DDPMPathLDM",
        ):
            gen.base_path = str(out / "generator")
        for part in (getattr(config, "explainer", None), gen):
            if part is not None and getattr(part, "visualize_gradients", False):
                print(f"visualize_gradients off for {type(part).__name__}")
                part.visualize_gradients = False
        respacing = getattr(
            getattr(config, "explainer", None), "timestep_respacing", None
        )
        if getattr(gen, "generator_type", None) == "DDPMPathLDM":
            respacing = None
        if (
            gen is not None
            and respacing is not None
            and hasattr(gen, "timestep_respacing")
        ):
            if str(gen.timestep_respacing) != str(respacing):
                print(
                    f"generator timestep_respacing {gen.timestep_respacing} -> {respacing} (explainer)"
                )
                gen.timestep_respacing = str(respacing)
        return out

    def _collect_batch(self, ctx, batch_size):
        """Draw batch_size correctly classified samples, as CFKD's get_batch."""
        predictor, datastack, output_size = (
            ctx["predictor"],
            ctx["datastack"],
            ctx["output_size"],
        )
        temperature = getattr(ctx["explainer_config"], "temperature", 1.0) or 1.0
        x_b, ys_b, yt_b, y_b, conf_b, hint_b = [], [], [], [], [], []
        cm_idx = ctx.setdefault("cm_idx", 0)
        guard = 0
        while len(x_b) < batch_size and guard < 50 * batch_size + 100:
            guard += 1
            y_source = int(cm_idx / output_size) % output_size
            y_target = int(cm_idx % output_size)
            cm_idx = (cm_idx + 1) % (output_size**2)
            if y_source == y_target:
                continue
            try:
                x, y = datastack.pop(int(y_source))
            except Exception as e:
                print(f"  datastack exhausted: {type(e).__name__}")
                break
            if isinstance(y, (list, tuple)):
                y = y[0]
            with torch.no_grad():
                logits = predictor(x.to(self.device).unsqueeze(0)).squeeze(0).cpu()
            if int(logits.argmax(-1)) == int(y) == y_source:
                x_b.append(x)
                ys_b.append(y_source)
                yt_b.append(torch.tensor(y_target))
                y_b.append(y)
                conf_b.append(torch.softmax(logits / temperature, -1)[y_target])
                hint_b.append(torch.zeros_like(x))
        ctx["cm_idx"] = cm_idx
        if not x_b:
            return None
        return {
            "x_list": torch.stack(x_b),
            "y_list": y_b,
            "y_target_list": torch.stack(yt_b),
            "y_source_list": ys_b,
            "y_target_start_confidence_list": conf_b,
            "hint_list": hint_b,
            "idx_list": [0] * len(x_b),
        }

    def _explain(self, ctx, batch, start_idx):
        base = str(self.output_dir / ctx["method_tag"] / "collages")
        Path(base).mkdir(parents=True, exist_ok=True)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        result = ctx["explainer"].explain_batch(
            batch=batch, base_path=base, start_idx=start_idx, mode="Benchmark"
        )
        if self.device == "cuda":
            torch.cuda.synchronize()
        return result, time.time() - t0

    def benchmark_method_sweep(
        self, config_path, batch_sizes, images_per_batch_size, max_batch_size
    ):
        """Time one method at increasing batch sizes until it runs out of memory."""
        rows = []
        system_info = self.get_system_info()
        try:
            config = load_yaml_config(config_path, CFKDConfig)
        except Exception:
            config = load_yaml_config(config_path)
        method_name = config.explainer.explainer_type
        if method_name == "ACE" and getattr(config.explainer, "method", None):
            if "ace" not in config.base_dir.lower().split("/")[-1]:
                method_name = config.explainer.method
        elif method_name == "SCE" and "lite" in config.base_dir.lower():
            method_name = "SCE_LITE"
        method_tag = method_name + "_" + Path(config_path).stem
        self._redirect_outputs(config, method_tag)

        predictor, _ = get_predictor(config.student)
        predictor = predictor.to(self.device).eval()
        generator = get_generator(config.generator)
        train_dl, val_dl, _ = create_dataloaders_from_datasource(
            datasource=None,
            config=config,
            test_config=getattr(config, "test_data", None),
            enable_hints=False,
        )
        mixer = DataloaderMixer(config.training, train_dl)
        joint_val = WeightedDataloaderList([val_dl])
        output_size = (
            config.task.output_channels
            if config.task and getattr(config.task, "output_channels", None)
            else config.data.output_size[0]
        )
        datastack = DataStack(mixer, output_size, transform=val_dl.dataset.transform)
        datastack.reset()
        explainer = CounterfactualExplainer(
            explainer_config=config.explainer,
            predictor=predictor,
            generator=generator,
            datasource=[mixer, joint_val],
            tracking_level=0,
        )
        ctx = dict(
            predictor=predictor,
            datastack=datastack,
            output_size=output_size,
            explainer=explainer,
            explainer_config=config.explainer,
            method_tag=method_tag,
        )

        def row(**kw):
            base = dict(
                method_name=method_name,
                config_path=config_path,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                total_time=0.0,
                time_per_sample=0.0,
                gpu_memory_peak=0.0,
                gpu_memory_allocated=0.0,
                cpu_memory_peak=self.process.memory_info().rss / 1024**2,
                num_samples=0,
                success_rate=0.0,
                failed_samples=0,
                avg_gradient_steps=0.0,
                avg_confidence=0.0,
                avg_l2_distance=0.0,
                **system_info,
            )
            base.update(kw)
            return BenchmarkMetrics(**base)

        batch = self._collect_batch(ctx, 1)
        _, upfront = self._explain(ctx, batch, 0)
        print(f"[{method_tag}] warm-up batch: {upfront:.1f} s", flush=True)

        start_idx = 1
        poller = GpuMemoryPoller()
        sizes = list(batch_sizes) if batch_sizes else None
        bs = sizes.pop(0) if sizes else 1
        while bs <= max_batch_size:
            n_batches = max(1, -(-images_per_batch_size // bs))
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            poller.start()
            total, n_img, n_cf, n_ok, conf_sum = 0.0, 0, 0, 0, 0.0
            status, err = "ok", None
            try:
                for _ in range(n_batches):
                    batch = self._collect_batch(ctx, bs)
                    if batch is None or len(batch["x_list"]) < bs:
                        status, err = "error", "not enough samples"
                        break
                    result, dt = self._explain(ctx, batch, start_idx)
                    start_idx += bs
                    total += dt
                    n_img += bs
                    confs = [
                        float(c) for c in result.get("y_target_end_confidence_list", [])
                    ]
                    n_cf += len(result.get("x_counterfactual_list", confs))
                    n_ok += sum(c >= 0.5 for c in confs)
                    conf_sum += sum(confs)
            except Exception as e:
                status, err = ("oom" if is_oom(e) else "error"), str(e)[:300]
                if status == "error":
                    import traceback

                    traceback.print_exc()
            device_peak = poller.stop()
            alloc = (
                torch.cuda.max_memory_allocated() / 1024**2
                if self.device == "cuda"
                else 0.0
            )
            reserved = (
                torch.cuda.max_memory_reserved() / 1024**2
                if self.device == "cuda"
                else 0.0
            )
            r = row(
                batch_size=bs,
                num_images=n_img,
                num_samples=n_cf,
                total_time=total,
                time_per_image=total / max(n_img, 1),
                time_per_sample=total / max(n_cf, 1),
                gpu_memory_peak=alloc,
                gpu_memory_reserved_peak=reserved,
                gpu_memory_device_peak=device_peak,
                success_rate=100.0 * n_ok / max(n_cf, 1),
                failed_samples=n_cf - n_ok,
                avg_confidence=conf_sum / max(n_cf, 1),
                upfront_time=upfront,
                status=status,
                error_occurred=status != "ok",
                error_message=err,
            )
            rows.append(r)
            self.results.append(r)
            self.save_results()
            print(
                f"[{method_tag}] B={bs:4d} status={status} images={n_img} cf={n_cf} "
                f"s/image={r.time_per_image:.2f} s/cf={r.time_per_sample:.2f} "
                f"alloc={alloc/1024:.1f}GB reserved={reserved/1024:.1f}GB device={device_peak/1024:.1f}GB",
                flush=True,
            )
            if status != "ok":
                break
            if sizes is None:
                bs *= 2
            elif sizes:
                bs = sizes.pop(0)
            else:
                break

        del predictor, generator, explainer, ctx
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return rows

    def run_benchmark(self):
        """Run benchmark for all methods"""
        print(f"\nStarting benchmark with {self.num_samples} samples per method")
        print(f"Results will be saved to: {self.output_dir}")
        print(f"Device: {self.device}")
        print(f"GPU: {self.get_system_info()['gpu_name']}\n")

        for config_path in self.config_paths:
            if self.sweep:
                try:
                    self.benchmark_method_sweep(
                        config_path,
                        self.batch_sizes,
                        self.images_per_batch_size,
                        self.max_batch_size,
                    )
                except Exception as e:
                    import traceback

                    traceback.print_exc()
                    print(f"ERROR in {config_path}: {e}")
                continue
            metrics = self.benchmark_method(config_path)
            if metrics is not None:
                self.results.append(metrics)

        self.save_results()

    def save_results(self):
        """Save benchmark results to CSV and summary text"""
        if not self.results:
            print("No results to save!")
            return

        df = pd.DataFrame([r.dict() for r in self.results])

        csv_path = self.output_dir / "benchmark_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nResults saved to: {csv_path}")

        summary_path = self.output_dir / "benchmark_summary.txt"
        with open(summary_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("COUNTERFACTUAL GENERATION BENCHMARK SUMMARY\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Number of samples per method: {self.num_samples}\n")
            f.write(f"Device: {self.device}\n")

            if self.results:
                system_info = self.get_system_info()
                f.write(f"GPU: {system_info['gpu_name']}\n")
                f.write(f"PyTorch version: {system_info['torch_version']}\n")
                f.write(f"CUDA version: {system_info['cuda_version']}\n")
                f.write(f"Python version: {system_info['python_version']}\n")
                f.write(f"node :{system_info['node']} \n")
            f.write("\n")

            df_sorted = df.sort_values("time_per_sample")

            df_success = df[~df["error_occurred"]]
            df_failed = df[df["error_occurred"]]

            if not df_success.empty:
                f.write("RANKING BY TIME PER SAMPLE (Successful runs only):\n")
                f.write("-" * 80 + "\n")
                df_sorted_success = df_success.sort_values("time_per_sample")
                for idx, row in df_sorted_success.iterrows():
                    f.write(
                        f"{row['method_name']:20s} | "
                        f"Time: {row['time_per_sample']:.4f}s | "
                        f"GPU: {row['gpu_memory_peak']:.1f}MB | "
                        f"CPU: {row['cpu_memory_peak']:.1f}MB | "
                        f"Success: {row['success_rate']:.1f}%\n"
                    )

            if not df_failed.empty:
                f.write("\n" + "-" * 80 + "\n")
                f.write("FAILED METHODS:\n")
                f.write("-" * 80 + "\n")
                for idx, row in df_failed.iterrows():
                    f.write(
                        f"{row['method_name']:20s} | Error: {row['error_message']}\n"
                    )

            f.write("\n" + "=" * 80 + "\n")
            f.write("DETAILED RESULTS:\n")
            f.write("=" * 80 + "\n\n")

            for _, row in df.iterrows():
                f.write(f"{row['method_name']}:\n")
                f.write(f"  Config: {row['config_path']}\n")
                f.write(f"  Timestamp: {row['timestamp']}\n")

                if row["error_occurred"]:
                    f.write(f"  ERROR: {row['error_message']}\n\n")
                    continue

                f.write(f"  Total time: {row['total_time']:.2f}s\n")
                f.write(f"  Time per sample: {row['time_per_sample']:.4f}s\n")
                f.write(f"  GPU memory peak: {row['gpu_memory_peak']:.2f} MB\n")
                f.write(
                    f"  GPU memory allocated: {row['gpu_memory_allocated']:.2f} MB\n"
                )
                f.write(f"  CPU memory peak: {row['cpu_memory_peak']:.2f} MB\n")
                f.write(f"  Samples processed: {row['num_samples']}\n")
                f.write(f"  Success rate: {row['success_rate']:.2f}%\n")
                f.write(f"  Failed samples: {row['failed_samples']}\n")
                f.write(f"  Avg gradient steps: {row['avg_gradient_steps']:.1f}\n")
                f.write(f"  Avg target confidence: {row['avg_confidence']:.4f}\n")
                f.write(f"  Avg L2 distance: {row['avg_l2_distance']:.4f}\n\n")

        print(f"Summary saved to: {summary_path}")

        print("\n" + "=" * 90)
        print("BENCHMARK COMPARISON")
        print("=" * 90)

        df_success = df[~df["error_occurred"]]
        if not df_success.empty:
            df_sorted_success = df_success.sort_values("time_per_sample")
            print(
                f"{'Method':<20} | {'Time/Sample':<12} | {'GPU Mem':<10} | {'CPU Mem':<10} | {'Success %':<10}"
            )
            print("-" * 90)
            for _, row in df_sorted_success.iterrows():
                print(
                    f"{row['method_name']:<20} | "
                    f"{row['time_per_sample']:>10.4f}s | "
                    f"{row['gpu_memory_peak']:>8.1f}MB | "
                    f"{row['cpu_memory_peak']:>8.1f}MB | "
                    f"{row['success_rate']:>9.1f}%"
                )

        df_failed = df[df["error_occurred"]]
        if not df_failed.empty:
            print("\nFailed methods:")
            for _, row in df_failed.iterrows():
                print(f"  {row['method_name']}: {row['error_message'][:60]}...")

        print("=" * 90 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark counterfactual generation methods"
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        required=True,
        help="Paths to config files for different methods",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of samples to generate counterfactuals for (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./benchmark_results",
        help="Directory to save results (default: ./benchmark_results)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run on (default: cuda)",
    )

    parser.add_argument(
        "--sweep-batch-size",
        action="store_true",
        help="Time each method at batch sizes 1, 2, 4, ... until out of memory",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Explicit batch sizes for the sweep (default: doubling from 1)",
    )
    parser.add_argument(
        "--images-per-batch-size",
        type=int,
        default=8,
        help="Images timed at each batch size (at least one batch; default: 8)",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=1024,
        help="Upper limit of the doubling sweep (default: 1024)",
    )

    args = parser.parse_args()

    for config_path in args.configs:
        if not os.path.exists(config_path):
            print(f"Error: Config file not found: {config_path}")
            return

    benchmark = CounterfactualBenchmark(
        config_paths=args.configs,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        device=args.device,
        sweep=args.sweep_batch_size,
        batch_sizes=args.batch_sizes,
        images_per_batch_size=args.images_per_batch_size,
        max_batch_size=args.max_batch_size,
    )

    benchmark.run_benchmark()


if __name__ == "__main__":
    main()
