# Reproducing the paper results

Each dataset directory contains its configurations, prompts, and statistical
entry point. Human labels live in [datasets/](../datasets/README.md); predictions
and result tables live in [evaluation_results/](../evaluation_results/README.md).

Install the shared statistical dependencies, then run commands from the repository root:

```bash
python -m pip install -r reproducibility/requirements.txt
python reproducibility/humanlike100/recompute.py
python reproducibility/speechjudge/recompute.py --check
python reproducibility/ttsds2/recompute.py
python reproducibility/speakbench/recompute.py
python reproducibility/s2sarena/recompute.py
```

| Experiment | Materials and scope |
|---|---|
| [Humanlike-100](humanlike100/) | Overall/eight-dimension scores, objective metrics, baselines, and ablations |
| [SpeechJudge-Eval](speechjudge/) | Naturalness preference on 1,000 synthetic-speech pairs |
| [TTSDS2](ttsds2/) | MOS correlations on 460 utterances from 20 systems |
| [SpeakBench](speakbench/) | Four-way response preference on 497 pairs |
| [S2S-Arena](s2sarena/) | Four-way response preference on 314 pairs |

The commands recompute saved results without model or API calls. Packaged
per-item outputs cover the experiments described in each guide, not every
row of every paper table. Individual guides document score selection, missing
repeat records, and annotation-mapping limits.

## Shared materials

- [Evidence construction](common/evidence/): frozen Stage-2 rules and main field exclusions.
- [Spoken-response evaluation](common/response_preference/): shared configuration, audio-only prompt, prompt renderer, output contract, fusion, and statistics.

Humanlike-100 TRACE uses Gemini-2.5-Flash. SpeakBench/S2S-Arena TRACE use
Qwen3-Omni-Thinking; their matched Audio-only/HEAR comparisons use
Gemini-3.5-Flash. These are distinct evaluated judge configurations.
