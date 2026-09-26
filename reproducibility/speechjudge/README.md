# SpeechJudge-Eval reproduction

[prompt.txt](prompt.txt) is the evaluated pairwise naturalness template;
[configuration.json](configuration.json) records its model, decoding, and
selection settings. Both conditions receive target text and audio A/B. HEAR
also appends the two acoustic evidence records. The task scores naturalness
on a 1–10 scale, rather than Humanlike-100's eight dimensions.

The Qwen3-Omni-30B-A3B-Thinking checkpoint ran through Transformers with
thinking disabled and a 512-token output budget. The source run collected
three valid outputs per pair and condition. **The paper's 62.1% / 68.2%
comparison and the bundled CSV select only the first valid output**; they
are not averages of three outputs. Score ties count as incorrect.

From the repository root:

```bash
python -m pip install -r reproducibility/requirements.txt
python reproducibility/speechjudge/recompute.py --check
```

This recomputes accuracy and the paired bootstrap interval from the saved
[predictions](../../evaluation_results/speechjudge/predictions.csv) and
[labels](../../datasets/speechjudge/labels.csv), without model inference.
See [data acquisition and manifest](../../datasets/speechjudge/README.md)
for source instructions.
The package covers the matched Audio-only / HEAR comparison; it does not
contain an inference runner or per-item outputs for every plotted baseline.
