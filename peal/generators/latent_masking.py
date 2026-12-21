"""Mask construction shared by the counterfactual generators."""

import os

import torch
import torchvision
from torch.nn import functional as F


def tiled_sample_noise(reference, n_samples, antithetic=False):
    """Noise for a latent batch tiled `n_samples` times."""
    batch = reference.shape[0]
    shape = reference.shape[1:]
    kwargs = {"device": reference.device, "dtype": reference.dtype}

    if not antithetic or n_samples < 2:
        return torch.randn(n_samples * batch, *shape, **kwargs)

    half = n_samples // 2
    eps = torch.randn(half * batch, *shape, **kwargs)
    parts = [eps, -eps]
    if n_samples % 2:
        parts.append(torch.randn(batch, *shape, **kwargs))

    return torch.cat(parts, dim=0)


def downsample_mask(mask, size, mode="nearest"):
    """Bring a pixel-resolution mask onto the latent grid."""
    if mode == "area":
        return F.interpolate(mask, size=size, mode="area")

    if mode == "majority":
        return (F.interpolate(mask, size=size, mode="area") >= 0.5).float()

    if mode != "nearest":
        raise ValueError(
            f"unknown mask_downsample '{mode}'; expected nearest, area or majority"
        )

    return F.interpolate(mask, size=size, mode="nearest")


class LatentMaskingMixin:
    """Threshold rules, coverage clamping and the latent-space mask."""

    def _mask_setting(self, name, default):
        """Read a mask setting from the config, then the instance."""
        if hasattr(self, name):
            return getattr(self, name)

        return getattr(self.config, name, default)

    def _threshold_mask(self, difference, inpaint, normalize):
        """Turn a signal map into the reverted mask."""
        mode = self._mask_setting("mask_threshold_mode", "relative_max")
        batch = difference.shape[0]
        flat = difference.reshape(batch, -1)
        cells = flat.shape[1]
        trailing = (1,) * (difference.dim() - 1)

        if mode == "quantile":
            k = min(cells, max(1, int(round((1.0 - inpaint) * cells))))
            kth = flat.topk(k, dim=1).values[:, -1]
            return (difference < kth.view(-1, *trailing)).float()

        if mode == "mass":
            share = max(0.0, min(1.0, 1.0 - inpaint))
            ordered, _ = flat.sort(dim=1, descending=True)
            total = ordered.sum(dim=1, keepdim=True)
            cumulative = ordered.cumsum(dim=1) / (total + 1e-12)
            k = (cumulative < share).sum(dim=1) + 1
            k = k.clamp(min=1, max=cells)
            kth = ordered.gather(1, (k - 1).view(-1, 1)).view(-1, *trailing)
            return (difference < kth).float()

        if mode == "zscore":
            median = flat.median(dim=1, keepdim=True).values
            mad = (flat - median).abs().median(dim=1, keepdim=True).values
            cut = (median + inpaint * mad).view(-1, *trailing)
            return (difference < cut).float()

        if mode != "relative_max":
            raise ValueError(
                f"unknown mask_threshold_mode '{mode}'; expected relative_max, "
                "quantile, mass or zscore"
            )

        if normalize:
            peak = flat.amax(dim=1).view(-1, *trailing)
            difference = difference / (peak + 1e-8)

        return (difference < inpaint).float()

    def _clamp_mask_coverage(self, mask, difference, inpaint):
        """Rebuild the mask at the nearest bound when coverage leaves the range."""
        bounds = self._mask_setting("mask_revert_bounds", [0.0, 1.0])
        low, high = float(bounds[0]), float(bounds[1])
        if low <= 0.0 and high >= 1.0:
            return mask

        reverted = float(mask.mean())
        target = None
        if reverted < low:
            target = low
        elif reverted > high:
            target = high

        if target is None:
            return mask

        previous = self._mask_setting("mask_threshold_mode", "relative_max")
        self.mask_threshold_mode = "quantile"
        try:
            return self._threshold_mask(difference, target, normalize=False)
        finally:
            self.mask_threshold_mode = previous

    def _signal_to_mask(self, signal, inpaint):
        """Shared last stage: average across steps, threshold, clamp coverage."""
        decay = float(self._mask_setting("mask_signal_ema", 0.0))
        if decay > 0.0:
            signal = signal / (
                signal.mean(dim=tuple(range(1, signal.dim())), keepdim=True) + 1e-12
            )
            previous = getattr(self, "_mask_signal_state", None)
            if previous is not None and previous.shape == signal.shape:
                signal = decay * previous + (1.0 - decay) * signal

            self._mask_signal_state = signal.detach()

        mask = self._threshold_mask(signal, inpaint, normalize=True)
        return self._clamp_mask_coverage(mask, signal, inpaint)

    def _latent_mask(self, x_t, latents, inpaint, vae_scale_factor, grad_signal=None):
        """Reverted mask built on the latent grid, without decoding."""
        channel_norm = bool(self._mask_setting("mask_channel_norm", False))
        signal_kind = self._mask_setting("mask_signal", "difference")

        signal = None
        if signal_kind in ("gradient", "relevance") and grad_signal is not None:
            if float(grad_signal.abs().amax()) > 0.0:
                signal = grad_signal.abs()

        if signal is None:
            signal = (x_t - latents).abs()
            if channel_norm:
                scale = latents.std(dim=(2, 3), keepdim=True)
                signal = signal / (scale + 1e-8)
        elif channel_norm:
            signal = signal / (signal.std(dim=(2, 3), keepdim=True) + 1e-8)

        signal = signal.sum(dim=1, keepdim=True)

        sigma = float(self._mask_setting("mask_gaussian_sigma", 2.0)) / float(
            vae_scale_factor
        )
        if sigma >= 0.3:
            kernel = int(2 * round(3 * sigma) + 1)
            signal = torchvision.transforms.functional.gaussian_blur(
                signal, kernel_size=kernel, sigma=sigma
            )

        return self._signal_to_mask(signal, inpaint)

    def _pixel_signal_mask(self, signal, dilation, inpaint):
        """Reverted mask from a signal that already lives in image pixels."""
        signal = signal.abs()
        if signal.dim() == 4 and signal.shape[1] > 1:
            signal = signal.sum(dim=1, keepdim=True)

        sigma = float(self._mask_setting("mask_gaussian_sigma", 2.0))
        if sigma > 0.0:
            kernel = int(dilation) | 1
            signal = torchvision.transforms.functional.gaussian_blur(
                signal, kernel_size=kernel, sigma=sigma
            )

        return self._signal_to_mask(signal, inpaint)

    def _log_mask_coverage(
        self, step_idx, kind, reverted_mask, reverted_latent, csv_path=None
    ):
        """One line per masked step: how much of the edit the mask reverts."""
        reverted = float(reverted_mask.mean())
        reverted_latent_fraction = float(reverted_latent.mean())
        print(
            f"mask coverage step {step_idx} [{kind}]: "
            f"reverted {reverted:.3f} of pixels, "
            f"{reverted_latent_fraction:.3f} of latent"
        )

        if csv_path is None:
            return

        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a") as csv_file:
            if write_header:
                csv_file.write(
                    "sample,step,kind,mask_space,reverted_pixels,reverted_latent\n"
                )

            csv_file.write(
                f"{getattr(self, '_sample_id', 0)},{step_idx},{kind},"
                f"{self._mask_setting('mask_space', 'pixel')},"
                f"{reverted:.6f},{reverted_latent_fraction:.6f}\n"
            )
