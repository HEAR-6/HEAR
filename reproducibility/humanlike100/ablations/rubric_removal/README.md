# Rubric and output-dimension comparisons

The eight Qwen3-Omni-Thinking comparisons each cover 100 Humanlike-100 audio
files with three valid outputs per audio. Results are in
[predictions.csv](../../../../evaluation_results/humanlike100/predictions/rubric_removal.csv).

From the repository root, with NumPy and SciPy installed:

```bash
python reproducibility/humanlike100/ablations/rubric_removal/recompute.py
```

The command averages the three overall scores and computes correlations with
the [mean human scores](../../../../datasets/humanlike100/mean_scores.csv). `--labels`
accepts a compatible mean table; `--output` saves the statistics.

| Omitted dimension | Pearson | Spearman |
|---|---:|---:|
| Rhythm & Pacing | .353 | .365 |
| Paralinguistic Cues | .337 | .339 |
| Non-lexical Vocal Sounds | .367 | .379 |
| Identity Consistency | .351 | .339 |
| Stress & Intonation | .332 | .344 |
| Acoustic Realism | .334 | .349 |
| Difficult-content Handling | .305 | .319 |
| Error Correction | .378 | .373 |

The audio and main HEAR evidence are shared. Each variant removes the named
output dimension and rebuilds the remaining seven rubric descriptions; some
retained descriptions change too. These are joint rubric/output variants.
Exact executed templates are in [prompts/](prompts), with settings in
[configurations.json](configurations.json).
