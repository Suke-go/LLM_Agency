"""GPU-side hidden-state extraction runner skeleton.

The script is safe to import on CPU-only machines. Heavy ML libraries are
imported only inside functions that run on the GPU host.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


CONDITION_FIELDS = {
    "agent_response": "agent",
    "user_response": "user",
    "neutral_response": "neutral",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract compact hidden-state vectors for AF-PT.")
    parser.add_argument("--model-id", required=True, help="Hugging Face model id or GPU-local path.")
    parser.add_argument("--input-jsonl", required=True, type=Path, help="Triad JSONL input.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Ignored artifact directory.")
    parser.add_argument("--layers", nargs="+", type=int, required=True, help="Layer indices to keep.")
    parser.add_argument("--pooling", default="last_token", choices=["last_token", "sequence_mean"])
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--allow-download", action="store_true", help="Allow weight downloads on GPU host.")
    return parser.parse_args(argv)


def load_model_and_tokenizer(
    model_id: str,
    *,
    revision: str | None = None,
    device_map: str = "auto",
    local_files_only: bool = True,
) -> tuple[Any, Any]:
    """Load model/tokenizer on the GPU host with lazy Transformers imports."""

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        local_files_only=local_files_only,
        output_hidden_states=True,
    )
    model.eval()
    return model, tokenizer


def run_extract(args: argparse.Namespace) -> Path:
    """Extract compact per-layer vectors and write a HiddenStateSummary JSONL."""

    import numpy as np
    import torch

    model, tokenizer = load_model_and_tokenizer(
        args.model_id,
        revision=args.revision,
        device_map=args.device_map,
        local_files_only=not args.allow_download,
    )
    records = _read_jsonl(args.input_jsonl)
    vector_dir = args.output_dir / "vectors"
    vector_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "hidden_state_summary.jsonl"

    summary_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for record in records:
            triad_id = str(record["triad_id"])
            prompt = str(record.get("prompt", ""))
            for field_name, condition in CONDITION_FIELDS.items():
                if field_name not in record:
                    continue
                text = _compose_text(prompt, str(record[field_name]))
                inputs = tokenizer(text, return_tensors="pt")
                if hasattr(model, "device"):
                    inputs = inputs.to(model.device)
                outputs = model(**inputs, output_hidden_states=True, use_cache=False)
                token_length = int(inputs["input_ids"].shape[-1])
                for layer in args.layers:
                    hidden = outputs.hidden_states[layer]
                    vector = _pool_hidden(hidden, pooling=args.pooling)
                    array = vector.detach().float().cpu().numpy()
                    vector_path = vector_dir / f"{triad_id}_{condition}_layer{layer}.npy"
                    np.save(vector_path, array)
                    summary_rows.append(
                        {
                            "triad_id": triad_id,
                            "condition": condition,
                            "layer": layer,
                            "pooling": args.pooling,
                            "vector_path": vector_path.as_posix(),
                            "token_length": token_length,
                            "model_name": args.model_id,
                            "metadata": {
                                "shape": list(array.shape),
                                "dtype": str(array.dtype),
                                "source_field": field_name,
                            },
                        }
                    )

    _write_jsonl(summary_path, summary_rows)
    return summary_path


def _pool_hidden(hidden, *, pooling: str):
    if pooling == "last_token":
        return hidden[0, -1, :]
    if pooling == "sequence_mean":
        return hidden[0].mean(dim=0)
    raise ValueError(f"unsupported pooling {pooling!r}")


def _compose_text(prompt: str, response: str) -> str:
    if prompt.strip():
        return f"{prompt.strip()}\n\n{response.strip()}"
    return response.strip()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row must be an object")
            records.append(value)
    return records


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    output_path = run_extract(parse_args(argv))
    print(output_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
