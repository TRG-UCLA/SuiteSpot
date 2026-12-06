"""Choosing the JAX device a search runs on."""

from __future__ import annotations

from dataclasses import dataclass

import jax


@dataclass(frozen=True)
class DeviceChoice:
    device: object          # a jax.Device
    platform: str           # "gpu" or "cpu"
    fallback: bool = False  # True when "auto" found no GPU

    def __str__(self) -> str:
        return f"{self.platform.upper()}{' (fallback)' if self.fallback else ''}: {self.device}"


def _available(platform: str) -> list:
    try:
        return list(jax.devices(platform))
    except RuntimeError:
        return []


def select_device(kind: str = "auto") -> DeviceChoice:
    """``"auto"`` (GPU if present, else CPU), ``"gpu"`` or ``"cpu"``."""
    kind = kind.lower()
    if kind not in ("auto", "gpu", "cpu"):
        raise ValueError("kind must be 'auto', 'gpu' or 'cpu'.")
    gpus = _available("gpu") if kind in ("auto", "gpu") else []
    if gpus:
        return DeviceChoice(gpus[0], "gpu")
    if kind == "gpu":
        raise RuntimeError("A GPU was requested but JAX does not see one.")
    cpus = _available("cpu")
    if not cpus:
        raise RuntimeError("JAX does not see a CPU device.")
    return DeviceChoice(cpus[0], "cpu", fallback=(kind == "auto"))


def available_devices() -> dict[str, list[str]]:
    return {p: [str(d) for d in _available(p)] for p in ("gpu", "cpu")}
