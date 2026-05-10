"""GPU-side generation runner skeleton for AF-PT interventions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate with optional AF-PT/CAA interventions.")
    parser.add_argument("--spec-json", required=True, type=Path, help="GenerationSpec JSON list or object.")
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--activation-bank", default=None, type=Path)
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
    """Load a causal LM on the GPU host with lazy Transformers imports."""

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
    )
    model.eval()
    return model, tokenizer


def run_generate(args: argparse.Namespace) -> Path:
    """Run generation jobs and write JSONL outputs."""

    import torch

    from afpt.generation_specs import generation_specs_from_records
    from afpt.interventions import InterventionSpec, register_forward_hooks

    raw_specs = _read_spec_records(args.spec_json)
    specs = generation_specs_from_records(raw_specs)
    if not specs:
        raise ValueError("no generation specs supplied")

    model, tokenizer = load_model_and_tokenizer(
        specs[0].model_id,
        revision=args.revision,
        device_map=args.device_map,
        local_files_only=not args.allow_download,
    )
    activation_bank = _load_activation_bank(args.activation_bank)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for spec in specs:
            if spec.model_id != specs[0].model_id:
                raise ValueError("this skeleton runner expects one model_id per invocation")

            hook_specs = [
                InterventionSpec(
                    layer=item.layer,
                    kind=item.mode,
                    angle_radians=item.angle_radians,
                    coefficient=item.coefficient,
                    token_index=item.token_index,
                    step_start=item.step_start,
                    step_end=item.step_end,
                    step_stride=item.step_stride,
                    basis_key=item.basis_key,
                    vector_key=item.vector_key,
                    layer_mask_key=item.layer_mask_key,
                    normalize_direction=item.normalize_direction,
                )
                for item in spec.interventions
                if item.mode != "none"
            ]
            # Acceptance contract:
            # - hooks target decoder block outputs selected by zero-based layer;
            # - token_index is relative to the sequence axis visible in the
            #   current forward pass;
            # - with generate() cache enabled, decode forwards may expose only
            #   the current token, so absolute prompt-token edits need either
            #   use_cache=False or explicit position_id tracking;
            # - Study 1 hidden-state extraction stays in gpu_extract_hidden_states.py
            #   via model(..., output_hidden_states=True, use_cache=False).
            handles = register_forward_hooks(model, hook_specs, activation_bank=activation_bank)
            try:
                inputs = tokenizer(spec.prompt, return_tensors="pt").to(model.device)
                if spec.sampling.seed is not None:
                    torch.manual_seed(spec.sampling.seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(spec.sampling.seed)
                with torch.no_grad():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=spec.sampling.max_new_tokens,
                        temperature=spec.sampling.temperature,
                        top_p=spec.sampling.top_p,
                        repetition_penalty=spec.sampling.repetition_penalty,
                        do_sample=spec.sampling.do_sample,
                    )
                prompt_length = int(inputs["input_ids"].shape[-1])
                completion_ids = output_ids[0, prompt_length:]
                text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
                if not text:
                    text = "[empty_generation]"
                token_length = int(completion_ids.shape[-1])
            finally:
                for hook_handle in handles:
                    hook_handle.remove()

            handle.write(
                json.dumps(
                    {
                        "response_id": spec.generation_id,
                        "prompt_id": spec.prompt_id,
                        "scenario": spec.scenario,
                        "condition": spec.condition,
                        "intervention_type": spec.intervention_type,
                        "target": spec.target,
                        "model_name": spec.model_id,
                        "seed": -1 if spec.sampling.seed is None else spec.sampling.seed,
                        "temperature": spec.sampling.temperature,
                        "top_p": spec.sampling.top_p,
                        "max_new_tokens": spec.sampling.max_new_tokens,
                        "response_text": text,
                        "token_length": token_length,
                        "generation_status": "ok",
                        "metadata": {"triad_id": spec.triad_id, **dict(spec.metadata)},
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                )
                + "\n"
            )
    return args.output_jsonl


def _read_spec_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "records" in payload:
        payload = payload["records"]
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        raise ValueError("spec JSON must be an object, list, or object with records")
    return payload


def _load_activation_bank(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    import torch

    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("activation bank must load as a dictionary")
    return payload


def main(argv: list[str] | None = None) -> int:
    output_path = run_generate(parse_args(argv))
    print(output_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
