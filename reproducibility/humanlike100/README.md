# Humanlike-100 evaluation

Compute Pearson and Spearman correlations from the
[saved predictions](../../evaluation_results/humanlike100/predictions/audiollm.csv) and
[mean human scores](../../datasets/humanlike100/mean_scores.csv):

```bash
python reproducibility/humanlike100/recompute.py
```

Run from the repository root with NumPy and SciPy installed. `--labels` accepts
a compatible mean-score table for the same 100 IDs; `--output` saves the report.
The command performs local statistics only.

| Results | Aggregation |
|---|---|
| Qwen3-Omni-Thinking HEAR and four input comparisons | Mean of three valid outputs per audio |
| Gemini-3.5-Flash Audio-only and HEAR | Mean of three valid outputs per audio |
| Qwen3-Omni-Thinking Audio-only | Provided per-audio means; repeat counts are unavailable |
| Raw JSON | Mean of available outputs: 86 audio files have three, 14 have two |
| Objective baselines | One scalar per audio, correlated with each human target |

[Configurations](configurations.json) record the selected inference settings.
The four input comparisons share their recorded control configuration; they
are not isolated removals from the final HEAR configuration.
The Qwen3-Omni-Thinking Audio-only scores provide the overall comparison only.

Default dimension correlations use the current paper's column mapping in
[dimension_mapping.json](dimension_mapping.json). The Para/Non correspondence
to the annotation definitions remains to be confirmed; human-rating values
have not been exchanged or relabeled.

For objective metrics, `higher_is_better_score` already reverses WER; the
aggregator does not negate it again. Each baseline scalar is compared with all
human targets and does not represent eight separate predicted dimensions.

Sample IDs `1_humanlike100` through `100_humanlike100` match the
[audio filenames and ratings](../../datasets/humanlike100/README.md).
See the [paper result tables](../../evaluation_results/README.md) for coverage
and final reported values.

## Baselines and ablations

The executed [main prompt](prompt.txt) assigns the overall score independently
of the eight dimensions. Additional entry points use the same saved labels:

| Comparison | Guide | Command |
|---|---|---|
| Auto-ATT | [Configuration and prompt](baselines/auto_att/) | `python reproducibility/humanlike100/baselines/auto_att/recompute.py` |
| TRACE | [Configuration and prompt](baselines/trace/) | `python reproducibility/humanlike100/baselines/trace/recompute.py` |
| Rubric/output removal | [Eight variants](ablations/rubric_removal/) | `python reproducibility/humanlike100/ablations/rubric_removal/recompute.py` |
| Additional observations | [Ten variants](ablations/additional_observations/) | `python reproducibility/humanlike100/ablations/additional_observations/recompute.py --check` |

The [natural-language conversion template](ablations/natural_language_prompt.txt)
records the evidence-conversion comparison. Main evidence construction is in
[common/evidence](../common/evidence/).

The Chinese-language instructions used to summarize the shared human rating
criteria are preserved in
[human_annotation_instructions_zh.md](human_annotation_instructions_zh.md).
