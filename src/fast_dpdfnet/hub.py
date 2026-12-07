"""Download and cache official Apache-2.0 DPDFNet ONNX checkpoints from Hugging Face."""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

HF_BASE_URL = "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx"

MODEL_REGISTRY: dict[str, str] = {
    "baseline": "dpdfnet_baseline.onnx",
    "dpdfnet_baseline": "dpdfnet_baseline.onnx",
    "dpdfnet2": "dpdfnet2.onnx",
    "dpdfnet4": "dpdfnet4.onnx",
    "dpdfnet8": "dpdfnet8.onnx",
    "dpdfnet2_8khz": "dpdfnet2_8khz.onnx",
    "dpdfnet2_48khz_hr": "dpdfnet2_48khz_hr.onnx",
}


def default_cache_dir() -> Path:
    env_dir = os.environ.get("FAST_DPDFNET_CACHE")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return Path.home() / ".cache" / "fast-dpdfnet"


def resolve_upstream_onnx(model_or_path: str | Path, cache_dir: str | Path | None = None) -> Path:
    """Resolve a local ONNX file path or download a named upstream Ceva-IP/DPDFNet model."""
    candidate = Path(model_or_path)
    if candidate.is_file():
        return candidate.resolve()

    key = str(model_or_path).strip().lower()
    if key.endswith(".onnx"):
        key = key[:-5]
    if key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model {model_or_path!r}. Pass a local .onnx path or one of: {valid}")

    filename = MODEL_REGISTRY[key]
    dest_dir = Path(cache_dir) if cache_dir else default_cache_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    if dest.is_file() and dest.stat().st_size > 100_000:
        return dest

    upstream_filename = "baseline.onnx" if filename == "dpdfnet_baseline.onnx" else filename
    url = f"{HF_BASE_URL}/{upstream_filename}"
    tmp_dest = dest.with_suffix(".onnx.part")
    req = urllib.request.Request(url, headers={"User-Agent": "fast-dpdfnet/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_dest, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp_dest.replace(dest)
    return dest
