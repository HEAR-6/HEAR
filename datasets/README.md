# Datasets

| Data package | Evaluated subset | Evaluation entry |
|---|---|---|
| [Humanlike-100](humanlike100) | 100 utterances, overall and eight dimensions | [Correlations](../reproducibility/humanlike100) |
| [SpeechJudge-Eval](speechjudge) | 1,000 naturalness-preference pairs | [Preference accuracy](../reproducibility/speechjudge) |
| [TTSDS2](ttsds2) | 460 utterances, 20 systems, four domains | [System correlations](../reproducibility/ttsds2) |
| [SpeakBench](speakbench) | 497 spoken-response pairs | [Preference accuracy](../reproducibility/speakbench) |
| [S2S-Arena](s2sarena) | 314 spoken-response pairs | [Preference accuracy](../reproducibility/s2sarena) |

External packages contain the human labels used for the reported comparisons,
sample manifests, and source instructions. Predictions and result tables are
stored once under [evaluation_results/](../evaluation_results/README.md).

## Humanlike-100

Humanlike-100 evaluates perceived human-likeness. It contains 50 human recordings
and 50 generated utterances: five from each of ten TTS systems. Target texts
cover Chinese, English, and mixed-script speech. Ten annotators rate an overall
score and eight dimensions on a 1–5 scale, yielding 9,000 score values.

The [Humanlike-100 data package](humanlike100/README.md) includes 100 WAV files,
1,000 annotator–utterance records in `ratings.csv`, 100 per-utterance mean-score
rows in `mean_scores.csv`, and `audio_manifest.csv`. The sample IDs
`1_humanlike100` through `100_humanlike100` are identical to the WAV filename
stems and the IDs used in saved results. Validate the package from the
repository root with:

```bash
python datasets/humanlike100/validate.py
```

The offline aggregation scripts use the included mean scores by default. See
[the aggregation instructions](../reproducibility/humanlike100/README.md) for commands
and the optional `--labels` override.

## External audio

Each external package identifies its original providers and available source
revisions. Obtain audio from those providers under their terms. Offline evaluation
uses the included labels and saved predictions without downloading audio.

## HEAR-H

[HEAR-HSet](https://huggingface.co/datasets/dinosaaaur/HEAR-HSet) is a separate
conditioned speech-generation resource with 2,702 prompt–target pairs:
1,102 Expressive, 1,106 Paralinguistic, and 494 Hard-content pairs. Its fixed
revision and reconstruction manifest are not included in this repository.
