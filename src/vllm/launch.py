"""Serve the local Qwen3.5-2B checkpoint with vLLM."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

MODEL_NAME = "Qwen/Qwen3.5-2B"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / MODEL_NAME


def launch(model_dir: Path = DEFAULT_MODEL_DIR, port: int = 8081, max_model_len: int = 5120) -> int:
    """Run the vLLM server until it exits and return its exit code."""
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            str(model_dir),
            "--served-model-name",
            MODEL_NAME,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            str(max_model_len),
            "--language-model-only",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="local Hugging Face checkpoint directory",
    )
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--max-model-len", type=int, default=5120)
    args = parser.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    if not (model_dir / "config.json").is_file():
        parser.error(f"Model configuration not found in {model_dir}")

    index = model_dir / "model.safetensors.index.json"
    weight_files = {"model.safetensors"}
    if index.is_file():
        weight_files = set(json.loads(index.read_text())["weight_map"].values())
    missing = sorted(name for name in weight_files if not (model_dir / name).is_file())
    if missing:
        parser.error(f"Missing weights in {model_dir}: {', '.join(missing)}")

    return launch(model_dir, args.port, args.max_model_len)


if __name__ == "__main__":
    raise SystemExit(main())
