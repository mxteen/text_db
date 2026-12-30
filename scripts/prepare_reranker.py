"""Download and verify a pre-quantized INT8 ONNX bge-reranker-v2-m3 catalog.

The default source is the ONNX Community conversion published on Hugging Face:
https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX
It contains tokenizer files and onnx/model_quantized.onnx.

Usage (from the project root after run.bat / run.sh has prepared .venv):
    .venv\\Scripts\\python scripts\\prepare_reranker.py       (Windows)
    HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/prepare_reranker.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import RERANKER_MODEL_DIR, RERANKER_MODEL_FILE  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download an INT8 ONNX bge-reranker-v2-m3 model and tokenizer."
    )
    parser.add_argument(
        "--repo",
        default="onnx-community/bge-reranker-v2-m3-ONNX",
        help="Hugging Face repository containing onnx/model_quantized.onnx",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / RERANKER_MODEL_DIR),
        help="Local directory for the model and tokenizer",
    )
    parser.add_argument(
        "--model-file",
        default=RERANKER_MODEL_FILE,
        help="Path to the quantized ONNX file inside the repository/output directory",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Hugging Face access token",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the model file is already present",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output).expanduser().resolve()
    model_rel = Path(args.model_file)
    onnx_path = output_dir / model_rel
    tokenizer_marker = output_dir / "tokenizer.json"

    if onnx_path.is_file() and onnx_path.stat().st_size > 0 and (
        tokenizer_marker.is_file() or (output_dir / "tokenizer_config.json").is_file()
    ) and not args.force:
        print(f"Reranker artifact already exists: {onnx_path}")
        return 0

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "huggingface_hub is not installed. Run run.bat / run.sh or: "
            "uv pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.repo} -> {output_dir}")
    print(f"Requested ONNX file: {model_rel.as_posix()}")

    # Download files one by one via resolve URLs. This avoids listing the whole
    # repository tree (which is rate-limited) and keeps only required files.
    tokenizer_candidates = [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "config.json",
        "sentencepiece.bpe.model",
        "tokenizer.model",
        "vocab.txt",
        "merges.txt",
    ]

    try:
        hf_hub_download(
            repo_id=args.repo,
            filename=model_rel.as_posix(),
            local_dir=str(output_dir),
            token=args.token,
            force_download=args.force,
        )
    except Exception as exc:
        print(f"Failed to download {model_rel.as_posix()}: {exc}", file=sys.stderr)
        print(
            "If Hugging Face is unreachable, try a mirror, for example:\n"
            "  PowerShell: $env:HF_ENDPOINT='https://hf-mirror.com'; "
            ".venv\\Scripts\\python scripts\\prepare_reranker.py\n"
            "  Linux:      HF_ENDPOINT=https://hf-mirror.com "
            ".venv/bin/python scripts/prepare_reranker.py\n"
            "Or download a pre-quantized ONNX catalog manually and place the tokenizer "
            "files plus the ONNX model at the configured paths.",
            file=sys.stderr,
        )
        return 1

    try:
        from huggingface_hub.errors import EntryNotFoundError, RemoteEntryNotFoundError

        missing_file_errors = (EntryNotFoundError, RemoteEntryNotFoundError)
    except ImportError:
        missing_file_errors = ()

    for filename in tokenizer_candidates:
        try:
            hf_hub_download(
                repo_id=args.repo,
                filename=filename,
                local_dir=str(output_dir),
                token=args.token,
                force_download=args.force,
            )
        except missing_file_errors:
            # Optional tokenizer files differ between repositories/exports.
            continue
        except Exception as exc:
            print(f"Failed to download {filename}: {exc}", file=sys.stderr)
            return 1

    if not onnx_path.is_file() or onnx_path.stat().st_size == 0:
        print(
            f"Download finished, but {onnx_path} was not found.\n"
            "Check the repository layout or pass a different --repo/--model-file.",
            file=sys.stderr,
        )
        return 1

    if not (tokenizer_marker.is_file() or (output_dir / "tokenizer_config.json").is_file()):
        print(
            f"Download finished, but no tokenizer files were found in {output_dir}.\n"
            "Check that the repository contains tokenizer.json or tokenizer_config.json.",
            file=sys.stderr,
        )
        return 1

    print(f"Reranker artifact is ready: {onnx_path}")
    print(f"Tokenizer directory: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
