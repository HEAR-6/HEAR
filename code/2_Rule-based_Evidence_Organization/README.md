# Stage 2: rule-based evidence organization

This directory documents the generic Stage-2 implementation. The ICLR 2027
main experiments use the separate [frozen rules and field exclusions](../../reproducibility/README.md),
which retain tool-observation records. These two configurations are not
interchangeable.

The generic implementation converts numeric Stage-1 observations into three
top-level fields:

- `global_tags`: utterance-wide prosody, acoustic, and speaker-stability tags;
- `word_level`: aligned token timing/prosody tags; and
- `segment_level`: linguistic-segment summaries, including localized ECAPA
  stability tags.

No fourth evidence level is emitted. In particular, Stage-1
`acoustic_features` and `speaker_stability_ecapa` numbers are consumed by the
rules below rather than copied to a top-level `tool_observations` object.

## Librosa/Praat to global tags

These boundaries match the rules used by the Stage-1 acoustic analyzer.
Intervals are lower-inclusive and upper-exclusive except for the final bin.

| Input | Rule | Output tag |
|---|---|---|
| RT60 | `<0.05`, `<0.10`, `<2`, `<5`, otherwise | `abnormally_short`, `very_short`, `normal`, `long`, `abnormally_long` |
| Local jitter (%) | `<0.1`, `<0.5`, `<1`, `<2`, otherwise | `very_low_possible_synthetic`, `low`, `normal`, `slightly_high`, `abnormally_high` |
| Local shimmer (%) | `<0.5`, `<2`, `<5`, `<10`, otherwise | `very_low_possible_synthetic`, `low`, `normal`, `slightly_high`, `abnormally_high` |
| HNR (dB) | `<5`, `<10`, `<20`, otherwise | `low_noisy`, `moderate`, `normal`, `high_clear` |
| Mean MFCC standard deviation | `<1`, `<5`, `<15`, otherwise | `abnormally_stable_possible_synthetic`, `stable`, `normal`, `highly_variable` |
| F0 coefficient of variation (`std/mean`) | `<0.05`, `<0.12`, `<0.30`, otherwise | `very_flat`, `limited`, `varied`, `highly_varied` |

`acoustic_realism_tag` summarizes the number of explicit warning bins. These
tags are auxiliary cues, not diagnoses: very low perturbation can be produced
by clean natural speech, and high perturbation can reflect expressive or noisy
recordings.

## ECAPA to global and segment tags

Stage 1 extracts ECAPA embeddings with a 6-second window and 3-second hop after
Sidon speech isolation. Each `adjacent_similarities[i]` value is the cosine
similarity between two consecutive windows.

| Adjacent similarity | Tag |
|---:|---|
| `<0.70` | `possible_timbre_drift` |
| `0.70–<0.80` | `unstable` |
| `0.80–<0.85` | `borderline` |
| `>=0.85` | `stable` |

The thresholds are explicit experiment heuristics, not universal speaker-
verification operating points. `possible_timbre_drift` therefore means that
the AudioLLM should inspect the corresponding audio region; it does not assert
that the speaker definitely changed.

The global tag reports the most severe transition in the utterance. At segment
level, a transition is localized to the overlap of its two ECAPA windows. A
linguistic segment overlapping that interval receives the transition tag; a
segment with no ECAPA transition coverage is `not_assessable`.
