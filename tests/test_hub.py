from __future__ import annotations

import io
from pathlib import Path

import pytest

from fast_dpdfnet.hub import resolve_upstream_onnx


@pytest.mark.parametrize("model", ["baseline", "dpdfnet_baseline"])
def test_baseline_download_uses_upstream_filename_and_preserves_cache_name(
    model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    urls = []

    def fake_urlopen(request, timeout):
        urls.append(request.full_url)
        return io.BytesIO(b"model")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    result = resolve_upstream_onnx(model, cache_dir=tmp_path)

    assert urls == ["https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx/baseline.onnx"]
    assert result == tmp_path / "dpdfnet_baseline.onnx"
    assert result.read_bytes() == b"model"
