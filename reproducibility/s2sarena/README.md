# S2S-Arena reproduction

The paper evaluates 314 spoken-response pairs. [prompt.py](prompt.py) contains
the executed HEAR evidence routing and prompt construction for S2S-Arena.
HEAR evaluates Voice Quality and Paralinguistics; the final comparison reuses
the same pair's Audio-only Content decision before applying TRACE fusion.

The [shared configuration](../common/response_preference/configurations.json) records
Qwen3-Omni-Thinking TRACE and Gemini-3.5-Flash Audio-only / HEAR settings.
The Gemini conditions use temperature 0, top-p 1, and `reasoning_effort=low`:
4,096 output tokens for Audio-only and 2,048 for HEAR. Their common
[audio-only prompt](../common/response_preference/audio_only_prompt.py) is stored once.

```bash
python reproducibility/common/response_preference/render_prompt.py --dataset s2sarena --condition hear --row row.json
python reproducibility/s2sarena/recompute.py
```

See [shared prompt inputs](../common/response_preference/README.md) for `row.json`.
These commands construct prompts and recompute saved statistics without inference.
The text-only TRACE baseline uses the upstream feature-blueprint prompt at the
revision recorded in the shared configuration.

| Material | Location |
|---|---|
| Human labels, sample manifest, and audio acquisition | [datasets/s2sarena](../../datasets/s2sarena) |
| Final predictions and paper table | [evaluation_results/s2sarena](../../evaluation_results/s2sarena) |
| Statistics and fusion rules | [Shared implementation](../common/response_preference/) |

TRACE, Audio-only, and HEAR obtain 45.2%, 45.9%, and 47.8%, respectively.
