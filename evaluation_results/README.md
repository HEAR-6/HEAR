# Evaluation results

Results are organized by the datasets used for the ICLR 2027 submission.

| Dataset | Paper tables | Per-item scores |
|---|---|---|
| Humanlike-100 | [Main results](humanlike100/results.csv), [ablations](humanlike100/ablations.csv), [additional observations](humanlike100/additional_observations.csv) | [Predictions by evaluator](humanlike100/predictions) |
| SpeechJudge-Eval | [Results](speechjudge/results.csv) | [Predictions](speechjudge/predictions.csv), [human preferences](../datasets/speechjudge/labels.csv) |
| TTSDS2 | [Results](ttsds2/results.csv) | [Audio-only / HEAR scores](ttsds2/predictions.csv), [human MOS](../datasets/ttsds2/labels.csv) |
| SpeakBench | [Results](speakbench/results.csv) | [Three methods](speakbench/predictions.csv), [human preferences](../datasets/speakbench/labels.csv) |
| S2S-Arena | [Results](s2sarena/results.csv) | [Three methods](s2sarena/predictions.csv), [human preferences](../datasets/s2sarena/labels.csv) |

The Humanlike-100 TRACE row reproduces the manuscript's Gemini-2.5-Flash
baseline. Per-item files cover the available experiments, not every reported row.
Human labels and data acquisition instructions are kept once under
[datasets/](../datasets/README.md); this directory contains predictions and result tables.

## TRACE evaluation

| Evaluation | Method and model | Reported result |
|---|---|---|
| Humanlike-100 | TRACE, Gemini-2.5-Flash; one scalar per utterance | Pearson .356, Spearman .333 |
| SpeakBench / S2S-Arena | TRACE, Qwen3-Omni-Thinking; text-only feature blueprints | 54.3% / 45.2% |
| SpeakBench / S2S-Arena | Audio-only, Gemini-3.5-Flash | 59.4% / 45.9% |
| SpeakBench / S2S-Arena | HEAR, Gemini-3.5-Flash | 60.4% / 47.8% |

Humanlike-100 TRACE scores are in
[trace.csv](humanlike100/predictions/trace.csv).
Each spoken-response prediction names its `method` and `model`; TRACE baseline,
Audio-only, and HEAR are separate conditions.

Humanlike-100 aggregates available valid repeats. Qwen3 Audio-only supplies
per-audio means (`repeat=mean`); its repeat count is unspecified. Raw JSON has
three outputs for 86 utterances and two for 14. Other included AudioLLM,
rubric, and additional-observation conditions have three outputs per utterance.
Empty dimension cells mean those predictions are not included. TRACE's scalar
is compared with each human target, as in the manuscript.

SpeechJudge uses the first valid output, with ties counted as incorrect.
TTSDS2 averages three valid scores per utterance, then averages utterances
within each of 20 systems for pooled and domain-specific correlations. Its
HEAR scores use the evaluated MMS+AASIST route on 130 Wild utterances.
SpeakBench and S2S-Arena use the official TRACE fusion rules; S2S-Arena HEAR
reuses the paired Audio-only Content decision.

[Recompute the saved results](../reproducibility/README.md) without model inference.
