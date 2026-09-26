# Additional acoustic observations

These ten comparisons add observations to the main HEAR evidence and retain
the Qwen3-Omni-Thinking evaluator and human-likeness prompt. The reported result
is overall correlation on Humanlike-100.

From the repository root, with NumPy and SciPy installed:

```bash
python reproducibility/humanlike100/ablations/additional_observations/recompute.py --check
```

The command averages three valid outputs per audio and compares them with the
[mean human scores](../../../../datasets/humanlike100/mean_scores.csv). `--labels`
accepts a compatible 100-row mean table; `--output` saves the statistics.

| Additional observations | Pearson | Spearman |
|---|---:|---:|
| Acoustic artifacts | .331 | .384 |
| pYIN | .361 | .390 |
| CREPE | .303 | .371 |
| eGeMAPS | .372 | .438 |
| WavLM | .347 | .407 |
| HuBERT | .335 | .372 |
| SSL combination | .346 | .433 |
| Pitch ensemble | .339 | .402 |
| Artifacts + eGeMAPS | .343 | .398 |
| All candidate tools | .306 | .359 |

[Predictions](../../../../evaluation_results/humanlike100/predictions/additional_observations.csv)
contain 3,000 valid overall scores. The main HEAR scores are kept once in the
[Humanlike-100 results](../../../../evaluation_results/humanlike100/predictions/audiollm.csv).

[configurations.json](configurations.json) defines the observation groups and
insertion rules. `build_addition.py` combines supplied observations with the
base evidence at `tool_observations.added_step1_tools`; it preserves existing
fields and copies the full observation objects, including missing-value and
reliability information. It does not extract new measurements or run inference.
The shared [evaluation prompt](../../prompt.txt)
is provided separately.
