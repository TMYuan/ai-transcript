"""Tests for running llama-server"""

import httpx
import pytest

from aitranscript.core.llama_server import LlamaServer, LlamaServerError


def test_runs_only_inside_the_context(local_translation_config):
    """Should answer requests inside the context and be stopped after it"""
    config = local_translation_config
    with LlamaServer(config.server_path, config.model_path) as url:
        assert url.endswith("/v1")
        assert httpx.get(url).is_success

    with pytest.raises(httpx.ConnectError):
        httpx.get(url)


def test_server_that_stops_while_loading(local_translation_config):
    """Should report the server's own message"""
    config = local_translation_config
    config.model_path.write_text("broken")
    with pytest.raises(LlamaServerError, match="unable to allocate CUDA0 buffer"):
        with LlamaServer(config.server_path, config.model_path):
            pass


def test_not_enough_gpu_memory(local_translation_config, monkeypatch, tmp_path):
    """Should not start the server if the model does not fit"""
    nvidia_smi = tmp_path / "nvidia-smi"
    nvidia_smi.write_text("#!/bin/sh\necho 1\n")
    nvidia_smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")

    config = local_translation_config
    with config.model_path.open("wb") as model:
        model.truncate(2 * 2**20)
    with pytest.raises(LlamaServerError, match="Not enough GPU memory: model.gguf"):
        with LlamaServer(config.server_path, config.model_path):
            pass


def test_missing_files(local_translation_config, tmp_path):
    """Should name the missing file before anything is started"""
    config = local_translation_config
    with pytest.raises(LlamaServerError, match="model not found.*other.gguf"):
        LlamaServer(config.server_path, tmp_path / "other.gguf")
    with pytest.raises(LlamaServerError, match="program not found.*other-server"):
        LlamaServer(tmp_path / "other-server", config.model_path)
