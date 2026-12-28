"""Unit tests verifying Stage 6 CLI flags & defaults in 04_eval_local.py and 05_eval_frontier.py."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str, stub_mlx: bool = False):
    saved: dict[str, object | None] = {}
    if stub_mlx:
        # Allow importing CLI parser in headless/sandboxed environments without Metal GPU
        mlx_mod = types.ModuleType("mlx")
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.array = object  # type: ignore[attr-defined]
        mlx_mod.core = mlx_core  # type: ignore[attr-defined]
        for key, mod in (("mlx", mlx_mod), ("mlx.core", mlx_core)):
            saved[key] = sys.modules.get(key)
            if key not in sys.modules:
                sys.modules[key] = mod
    try:
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev  # type: ignore[assignment]


def test_eval_local_stage6_flags() -> None:
    mod = _load_module("eval_local_04_test", "scripts/04_eval_local.py", stub_mlx=True)

    # Locked greedy sampling constants
    assert mod.LOCKED_TEMPERATURE == 0.0
    assert mod.LOCKED_PRESENCE_PENALTY == 0.0
    assert mod.LOCKED_REPETITION_PENALTY == 1.0
    assert mod.LOCKED_ENABLE_THINKING is False

    # Dense OOD + explicit max_new_tokens=4096
    args_ood = mod.parse_args(
        ["--split", "data/splits/test_dense_ood.json", "--max-new-tokens", "4096"]
    )
    assert args_ood.split == pathlib.Path("data/splits/test_dense_ood.json")
    assert args_ood.max_new_tokens == 4096
    assert args_ood.use_degraded is False

    # Both --use-degraded and --use-degraded-images set use_degraded=True
    args_deg1 = mod.parse_args(["--split", "data/splits/test.json", "--use-degraded"])
    args_deg2 = mod.parse_args(["--split", "data/splits/test.json", "--use-degraded-images"])
    assert args_deg1.use_degraded is True
    assert args_deg2.use_degraded is True

    # MTP benchmark flags including --mtp-source-model
    args_mtp = mod.parse_args(
        [
            "--model",
            "outputs/val_sft_full_frozen_direct/checkpoints/epoch_03",
            "--split",
            "data/splits/test.json",
            "--max-samples",
            "20",
            "--benchmark-mtp",
            "--mtp-samples",
            "20",
            "--mtp-source-model",
            "Qwen/Qwen3.5-0.8B",
        ]
    )
    assert args_mtp.benchmark_mtp is True
    assert args_mtp.mtp_samples == 20
    assert args_mtp.max_samples == 20
    assert args_mtp.mtp_source_model == "Qwen/Qwen3.5-0.8B"


def test_eval_frontier_stage6_defaults_and_flags() -> None:
    mod = _load_module("eval_frontier_05_test", "scripts/05_eval_frontier.py")

    assert mod.DEFAULT_CLAUDE_CLI_MODEL == "claude-sonnet-5-5"

    args_default = mod.parse_args([])
    assert args_default.backend == "claude-cli"
    assert args_default.few_shot_text == 2
    assert args_default.few_shot_images == 0
    assert args_default.input_mode == "stream-json"
    assert args_default.resume is False
    assert args_default.use_degraded is False

    args_ood = mod.parse_args(
        [
            "--split",
            "data/splits/test_dense_ood.json",
            "--resume",
            "--use-degraded-images",
        ]
    )
    assert args_ood.split == pathlib.Path("data/splits/test_dense_ood.json")
    assert args_ood.resume is True
    assert args_ood.use_degraded is True

    # Verify strict zero-tool flags & model pin on ClaudeCodeCLIBackend
    backend = mod.ClaudeCodeCLIBackend(
        model=mod.DEFAULT_CLAUDE_CLI_MODEL,
        input_mode="stream-json",
        claude_bin="/usr/bin/true",
    )
    cmd = backend.build_command()
    assert "--tools" in cmd and cmd[cmd.index("--tools") + 1] == ""
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "claude-sonnet-5-5"
    assert "--strict-mcp-config" in cmd
    assert "--no-session-persistence" in cmd
    assert "--safe-mode" in cmd
