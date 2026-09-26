# Humanlike-100

Humanlike-100 contains 100 utterances: 50 human recordings and 50 generated
utterances, with five generated utterances from each of ten TTS systems.
Ten anonymous annotators score overall human-likeness and eight dimensions on
an integer 1–5 scale: 1,000 annotator–utterance rows and 9,000 ratings.

| File | Contents |
|---|---|
| `audio/` | `1_humanlike100.wav` through `100_humanlike100.wav` |
| `audio_manifest.csv` | ID, audio path, partition, hash, size, duration, sample rate, channels |
| `ratings.csv` | Individual scores with anonymous IDs `rater_01`–`rater_10` |
| `mean_scores.csv` | Arithmetic means across ten annotators, one row per audio |
| `validate.py` | Audio, rating, and mean-score checks |

Sample IDs equal WAV filename stems and match the saved predictions. Join on
`audio_id` directly. The rating partitions `real` / `generated` correspond to
`human` / `machine` in the mean table. Overall is rated independently.

## Rating columns

| Stored field | Current paper result column |
|---|---|
| `overall_score` | Overall human-likeness |
| `rhythm_and_pace` | Rhythm & Pacing |
| `stress` | Stress & Intonation |
| `paralinguistics` | Paralinguistic Cues |
| `non_lexical_sounds` | Non-lexical Vocal Sounds |
| `identity_stability` | Identity Consistency |
| `environmental_realism` | Acoustic Realism |
| `error_correction` | Error Correction |
| `difficult_content_handling` | Difficult-content Handling |

The [evaluation mapping](../../reproducibility/humanlike100/dimension_mapping.json)
reproduces the paper columns. The Para/Non correspondence to the annotation
definitions still needs confirmation; the stored rating values are unchanged.

## Validate and use

From the repository root:

```bash
python datasets/humanlike100/validate.py
python reproducibility/humanlike100/recompute.py
```

Evaluation defaults to `mean_scores.csv`; `--labels` accepts a compatible table.
New inference requires matching target-text filenames such as
`1_humanlike100.txt`; target texts are not included here.

## Audio files

The waveform hashes match the inputs accompanying the saved main predictions.
The original sample rates, channels, and encodings are preserved. Duration
ranges from 1.48 to 31.94775 seconds (mean 10.01921 seconds).

`ratings.csv:duration_s` records annotation metadata; decoded durations are in
`audio_manifest.csv`. `60_humanlike100.wav` retains an oversized WAV data-length
header; its available audio payload is 8.5973125 seconds. The validator uses
the available samples and preserves the original bytes.
