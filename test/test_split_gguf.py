"""Tests for split GGUF (`name-00001-of-0000N.gguf`) handling and DFlash drafter detection."""

from pathlib import Path

import yaml

from llama_swap_config_autogen.config import create_settings_from_config, load_config
from llama_swap_config_autogen.generator import (
    extract_quantization_suffix,
    generate_full_config,
    is_draft_file,
    is_split_continuation,
    total_model_file_size,
)


def _generate(tmp_path: Path, models_dir: Path) -> dict:
    config_path = tmp_path / "base.yaml"
    config = {
        "models": [str(models_dir)],
        "macros": {"binary": "/app/llama-server", "default-params": "--jinja --ctx-size 32768"},
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)
    settings = create_settings_from_config(loaded, config_path)
    return generate_full_config(settings, loaded)


def test_quantization_suffix_ignores_split_shard_suffix():
    assert extract_quantization_suffix("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf") == "Q4_K_M"
    assert extract_quantization_suffix("Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf") == "IQ4_XS"
    assert extract_quantization_suffix("Model-BF16-00001-of-00003.gguf") == "BF16"


def test_is_split_continuation_only_for_shard_two_and_later():
    assert not is_split_continuation(Path("m-Q4_K_M-00001-of-00003.gguf"))
    assert is_split_continuation(Path("m-Q4_K_M-00002-of-00003.gguf"))
    assert is_split_continuation(Path("m-Q4_K_M-00003-of-00003.gguf"))
    assert not is_split_continuation(Path("m-Q4_K_M.gguf"))


def test_total_model_file_size_sums_all_shards(tmp_path: Path):
    (tmp_path / "m-Q4_K_M-00001-of-00002.gguf").write_bytes(b"a" * 10)
    (tmp_path / "m-Q4_K_M-00002-of-00002.gguf").write_bytes(b"b" * 5)
    assert total_model_file_size(tmp_path / "m-Q4_K_M-00001-of-00002.gguf") == 15
    (tmp_path / "single-Q4_K_M.gguf").write_bytes(b"c" * 7)
    assert total_model_file_size(tmp_path / "single-Q4_K_M.gguf") == 7


def test_split_gguf_is_emitted_once_from_first_shard(tmp_path: Path):
    models_dir = tmp_path / "models"
    target = models_dir / "Qwen" / "Qwen4-35B-A3B" / "standard"
    target.mkdir(parents=True)
    for index in (1, 2):
        (target / f"Qwen4-35B-A3B-UD-Q4_K_M-0000{index}-of-00002.gguf").write_bytes(b"")

    output = _generate(tmp_path, models_dir)

    assert list(output["models"]) == ["qwen4-35b-a3b/standard:Q4_K_M"]
    cmd = output["models"]["qwen4-35b-a3b/standard:Q4_K_M"]["cmd"]
    assert "00001-of-00002.gguf" in cmd
    assert "00002-of-00002.gguf" not in cmd


def test_dflash_drafter_is_not_emitted_as_standalone_model(tmp_path: Path):
    assert is_draft_file(Path("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"))
    models_dir = tmp_path / "models"
    target = models_dir / "Muse-Glimmer" / "Muse-Glimmer-1.5-30B" / "standard"
    target.mkdir(parents=True)
    (target / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf").write_bytes(b"")
    (target / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf").write_bytes(b"")

    output = _generate(tmp_path, models_dir)

    assert list(output["models"]) == ["muse-glimmer-1.5-30b/standard:Q4_K"]


def test_extract_ngl_defaults_to_auto_when_not_specified():
    from llama_swap_config_autogen.generator import extract_ngl

    assert extract_ngl("llama-server -m x.gguf --n-gpu-layers 999 --ctx-size 4096") == 999
    assert extract_ngl("llama-server -m x.gguf -ngl 20") == 20
    assert extract_ngl("llama-server -m x.gguf --ctx-size 4096") == -1
