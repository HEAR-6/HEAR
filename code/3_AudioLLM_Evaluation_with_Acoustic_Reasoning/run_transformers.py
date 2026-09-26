#!/usr/bin/env python3
"""Evaluate HEAR evidence and raw audio with Qwen3-Omni Transformers.

Required environment variables:
  MODEL_PATH, INPUT_ROOT, AUDIO_ROOT, TEXT_ROOT, OUTPUT_ROOT

Optional environment variables:
  EVAL_SUBSETS, NUM_RUNS, SEED, MAX_NEW_TOKENS,
  TRANSFORMERS_ATTN_IMPLEMENTATION, MAX_MEMORY_PER_GPU_GIB,
  MAX_MEMORY_CPU_GIB, SMOKE_PREFILL_EMPTY_THINK

``SMOKE_PREFILL_EMPTY_THINK`` is disabled by default.  Enabling it shortens a
software smoke test by skipping hidden thinking, but the resulting scores must
not be reported as formal evaluation results.
"""

from __future__ import annotations

import json
import os
import re
import time
import hashlib
from pathlib import Path
from typing import Iterator

import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from output_contract import parse
from valid_trials import next_trials


PROMPT_FILE = "Human-likeness Judging Prompt.txt"
DIMS = ['Rhythm & Pacing','Paralinguistic Cues','Non-lexical Vocal Sounds','Identity Consistency','Stress & Intonation','Acoustic Realism','Difficult-content Handling','Error Correction']
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")
SYSTEM_PROMPT = (
    "You are a professional speech perception evaluation expert. "
    "Your task is to assess the perceived human-likeness of a given speech sample."
)


def env_path(name: str) -> Path:
    value = os.environ.get(name, "").strip()
    if not value:
        raise EnvironmentError(f"Set environment variable {name}")
    return Path(value).expanduser().resolve()


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def extract_first_json(text: str) -> dict:
    return parse(text, dimensions=DIMS, overall='overall_human_likeness')[0]


def iter_samples(
    input_root: Path,
    audio_root: Path,
    text_root: Path,
) -> Iterator[tuple[str, str, Path, Path, Path]]:
    subsets = [
        value.strip()
        for value in os.environ.get(
            "EVAL_SUBSETS", "audio_human,audio_machine"
        ).split(",")
        if value.strip()
    ]
    if not subsets:
        raise ValueError("EVAL_SUBSETS is empty")

    found = 0
    for subset in subsets:
        evidence_dir = input_root / subset
        if not evidence_dir.is_dir():
            raise FileNotFoundError(f"Evidence subset not found: {evidence_dir}")
        for evidence_path in sorted(evidence_dir.glob("*.json")):
            base = evidence_path.stem
            audio_matches = [
                audio_root / subset / f"{base}{suffix}"
                for suffix in AUDIO_EXTENSIONS
                if (audio_root / subset / f"{base}{suffix}").is_file()
            ]
            if len(audio_matches) > 1:
                raise RuntimeError(
                    f"Ambiguous raw audio for {subset}/{base}: {audio_matches}"
                )
            audio_path = (
                audio_matches[0]
                if audio_matches
                else audio_root / subset / f"{base}.wav"
            )
            target_path = text_root / subset / f"{base}.txt"
            missing = [
                str(path)
                for path in (audio_path, target_path)
                if not path.is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Incomplete Stage 3 sample {subset}/{base}; missing: {missing}"
                )
            found += 1
            yield subset, base, evidence_path, audio_path, target_path
    if found == 0:
        raise RuntimeError(f"No evidence JSON files found under {input_root}")


def main() -> int:
    script_root = Path(__file__).resolve().parent
    model_path = env_path("MODEL_PATH")
    input_root = env_path("INPUT_ROOT")
    audio_root = env_path("AUDIO_ROOT")
    text_root = env_path("TEXT_ROOT")
    output_root = env_path("OUTPUT_ROOT")
    prompt_path = script_root / PROMPT_FILE
    prompt_template = prompt_path.read_text(encoding="utf-8")
    result_root = output_root / model_path.name / "human_likeness_judging"
    result_root.mkdir(parents=True, exist_ok=True)

    seed = int(os.environ.get("SEED", "1234"))
    num_runs = int(os.environ.get("NUM_RUNS", "3"))
    max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "8192"))
    retry_max_tokens = int(os.environ.get('RETRY_MAX_NEW_TOKENS',str(max(max_new_tokens,16384))))
    attention = os.environ.get("TRANSFORMERS_ATTN_IMPLEMENTATION", "sdpa")
    smoke_prefill = env_flag("SMOKE_PREFILL_EMPTY_THINK", default=False)
    if num_runs < 1:
        raise ValueError("NUM_RUNS must be at least 1")
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 3 currently requires at least one CUDA GPU")

    gpu_memory = os.environ.get("MAX_MEMORY_PER_GPU_GIB", "30") + "GiB"
    cpu_memory = os.environ.get("MAX_MEMORY_CPU_GIB", "256") + "GiB"
    max_memory: dict[int | str, str] = {
        index: gpu_memory for index in range(torch.cuda.device_count())
    }
    max_memory["cpu"] = cpu_memory

    print(f"[INFO] model={model_path}")
    print(f"[INFO] attention={attention}, GPUs={torch.cuda.device_count()}")
    print(f"[INFO] result_root={result_root}")
    if smoke_prefill:
        print("[WARN] SMOKE_PREFILL_EMPTY_THINK is enabled; outputs are smoke-only")

    samples = list(iter_samples(input_root, audio_root, text_root))
    fingerprint=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    plan={'model':str(model_path),'prompt_sha256':fingerprint(prompt_path),'required_valid':num_runs,'seed':seed,'max_new_tokens':max_new_tokens,'retry_max_new_tokens':retry_max_tokens,'smoke_prefill':smoke_prefill,'inputs':[{'sample':f'{s}/{b}','evidence_sha256':fingerprint(e),'audio_sha256':fingerprint(a),'text_sha256':fingerprint(t)} for s,b,e,a,t in samples]}
    plan_path=result_root/'evaluation_plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text())!=plan:
            raise RuntimeError('Inputs or settings changed; use a new OUTPUT_ROOT to preserve previous attempts')
    else:
        if any(result_root.rglob('*.json')):
            raise RuntimeError('Existing legacy outputs found; use a new OUTPUT_ROOT for valid-trial collection')
        plan_path.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')

    load_start = time.time()
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        model_path,
        dtype="auto",
        device_map="auto",
        max_memory=max_memory,
        low_cpu_mem_usage=True,
        attn_implementation=attention,
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)
    print(f"[INFO] model loaded in {time.time() - load_start:.1f}s")

    progress_path = result_root/'attempt_progress.json'
    records: list[dict[str, object]] = json.loads(progress_path.read_text())['records'] if progress_path.exists() else []
    for record in records:
        if fingerprint(result_root/record['raw_output'])!=record['raw_sha256']:
            raise RuntimeError('Saved attempt hash mismatch; refusing to resume')
    units=[('hear',f'{s}/{b}') for s,b,*_ in samples]
    lookup={f'{s}/{b}':(i,item) for i,item in enumerate(samples,1) for s,b,*_ in [item]}
    while True:
        pending=next_trials(records,units,target=num_runs)
        if not pending:break
        for trial in pending:
            sample_index, (
            subset,
            base,
            evidence_path,
            audio_path,
            target_path,
            ) = lookup[trial['sample']]
            run_index=trial['valid_index']
            attempt=trial['attempt']
            token_budget=retry_max_tokens if trial['had_truncation'] else max_new_tokens
            target_text = target_path.read_text(encoding="utf-8").strip()
            if not target_text:
                raise ValueError(f"Target text is empty: {target_path}")
            evidence = evidence_path.read_text(encoding="utf-8")
            filled_prompt = prompt_template.replace(
                "【target_text】", target_text
            ).replace("【evidence】", evidence)
            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": str(audio_path)},
                        {"type": "text", "text": filled_prompt},
                    ],
                },
            ]
            prompt = processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
            )
            if smoke_prefill:
                prompt += "<think>\n</think>\n"
            audios, images, videos = process_mm_info(
                conversation, use_audio_in_video=False
            )
            inputs = processor(
                text=prompt,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            )
            inputs = inputs.to(model.device).to(model.dtype)

            run_seed = seed + attempt * 100_000 + sample_index
            torch.manual_seed(run_seed)
            torch.cuda.manual_seed_all(run_seed)
            started = time.time()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    return_audio=False,
                    thinker_return_dict_in_generate=True,
                    use_audio_in_video=False,
                    thinker_max_new_tokens=token_budget,
                    thinker_do_sample=True,
                    thinker_temperature=0.6,
                    thinker_top_p=0.95,
                    thinker_top_k=20,
                    thinker_repetition_penalty=1.05,
                )
            text_ids = generated[0] if isinstance(generated, tuple) else generated
            sequences = text_ids.sequences if hasattr(text_ids, "sequences") else text_ids
            decoded = processor.batch_decode(
                sequences[:, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            subset_dir = result_root / subset
            subset_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{base}_{run_index}"
            attempt_dir=result_root/'attempts'/subset
            attempt_dir.mkdir(parents=True,exist_ok=True)
            raw_path = attempt_dir / f"{base}_{attempt}.txt"
            json_path = subset_dir / f"{stem}.json"
            error_path = attempt_dir / f"{base}_{attempt}.error.txt"
            raw_path.write_text(decoded, encoding="utf-8")
            generated_tokens=int(sequences.shape[1]-inputs['input_ids'].shape[1])
            finish_reason='length' if generated_tokens>=token_budget else 'stop'
            valid=False
            error=None
            try:
                parsed = parse(decoded,finish_reason,dimensions=DIMS,overall='overall_human_likeness')[0]
                json_path.write_text(
                    json.dumps(parsed, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                error_path.unlink(missing_ok=True)
                (subset_dir/f'{stem}.txt').write_text(decoded,encoding='utf-8')
                valid=True
            except Exception as exc:
                error=str(exc)
                error_path.write_text(
                    f"JSON parse failed: {exc}\n\n{decoded}", encoding="utf-8"
                )

            elapsed = time.time() - started
            records.append(
                {
                    "subset": subset,
                    "sample": f'{subset}/{base}',
                    "condition": 'hear',
                    "attempt": attempt,
                    "run": run_index if valid else None,
                    "valid": valid,
                    "error": error,
                    "finish_reason": finish_reason,
                    "max_tokens": token_budget,
                    "output_tokens": generated_tokens,
                    "raw_output": str(raw_path.relative_to(result_root)),
                    "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                    "seed": run_seed,
                    "seconds": round(elapsed, 3),
                    "output": str(json_path.relative_to(output_root)) if valid else None,
                }
            )
            tmp=progress_path.with_suffix('.tmp')
            tmp.write_text(json.dumps({'required_valid_per_sample':num_runs,'records':records},ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(progress_path)
            print(f"[{'OK' if valid else 'RETRY'}] {subset}/{base}: attempt={attempt}, valid_index={run_index if valid else 'pending'}, {elapsed:.1f}s",flush=True)
            del inputs, generated, text_ids, sequences
            torch.cuda.empty_cache()

    manifest_name = os.environ.get("RUN_MANIFEST_NAME", "run_manifest.json").strip()
    if not manifest_name or Path(manifest_name).name != manifest_name:
        raise ValueError("RUN_MANIFEST_NAME must be a filename, not a path")
    manifest_path = result_root / manifest_name
    manifest_path.write_text(
        json.dumps(
            {
                "backend": "transformers",
                "model_name": model_path.name,
                "attention_implementation": attention,
                "max_new_tokens": max_new_tokens,
                "num_runs": num_runs,
                "completion_policy": 'first NUM_RUNS strictly valid outputs per sample; failures retained and not counted',
                "retry_max_new_tokens": retry_max_tokens,
                "base_seed": seed,
                "smoke_prefill_empty_think": smoke_prefill,
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[INFO] completed {len(records)} judgments; manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
