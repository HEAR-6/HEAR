# Auto-ATT on Humanlike-100

This baseline uses [AGI-Eval/Auto-ATT](https://huggingface.co/AGI-Eval/Auto-ATT)
revision `5dd1bb0b5d88f13613eb8b8d4716f7f906a55d00` on all 100 audio files.
Input is mono 16-kHz audio with deterministic one-token generation.
The scalar is `3 P(Good) + 2 P(Fair) + P(Bad)`, normalized across these tokens.
Stored scores retain six-decimal rounding.

```bash
python reproducibility/humanlike100/baselines/auto_att/recompute.py
```

Run from the repository root with NumPy and SciPy installed. The result is
**Pearson .351 / Spearman .332**, as reported in the Humanlike-100 main table.
The command checks scores, probabilities, audio fingerprints, and the prompt
against the shared [human ratings](../../../../datasets/humanlike100/mean_scores.csv).

| Material | Contents |
|---|---|
| [Predictions](../../../../evaluation_results/humanlike100/predictions/auto_att.csv) | 100 scalar scores, probabilities, and audio hashes |
| `configuration.json` | Model revision, inference settings, and reference statistics |
| `prompt.txt` | Executed prompt |

Each scalar is compared with the overall and eight human dimension targets.
Default columns follow the paper; the Para/Non correspondence to annotation
definitions remains to be confirmed. Auto-ATT is a trained specialist evaluator.
Weights and an inference runner are not included.
