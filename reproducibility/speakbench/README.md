# SpeakBench reproduction

The paper evaluates 497 spoken-response pairs. [prompt.py](prompt.py) contains
the executed HEAR evidence routing and prompt construction for SpeakBench.
Content uses the instruction and response audio; HEAR evidence is routed to
Voice Quality and Paralinguistics.

The [shared configuration](../common/response_preference/configurations.json) records
Qwen3-Omni-Thinking TRACE and Gemini-3.5-Flash Audio-only / HEAR settings.
The Gemini conditions use temperature 0, top-p 1, 4,096 output tokens, and
`reasoning_effort=low`. Their common
[audio-only prompt](../common/response_preference/audio_only_prompt.py) is stored once.

```bash
python reproducibility/common/response_preference/render_prompt.py --dataset speakbench --condition hear --row row.json
python reproducibility/speakbench/recompute.py
```

See [shared prompt inputs](../common/response_preference/README.md) for `row.json`.
These commands construct prompts and recompute saved statistics without inference.
The text-only TRACE baseline uses the upstream feature-blueprint prompt at the
revision recorded in the shared configuration.

| Material | Location |
|---|---|
| Human labels, sample manifest, and audio acquisition | [datasets/speakbench](../../datasets/speakbench) |
| Final predictions and paper table | [evaluation_results/speakbench](../../evaluation_results/speakbench) |
| Statistics and fusion rules | [Shared implementation](../common/response_preference/) |

TRACE, Audio-only, and HEAR obtain 54.3%, 59.4%, and 60.4%, respectively.
