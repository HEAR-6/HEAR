# TTSDS2 reproduction

[prompt.txt](prompt.txt) is the evaluated five-point naturalness template;
[configuration.json](configuration.json) records the Qwen3-Omni-30B-A3B-Thinking
settings and final aggregation. Audio-only receives the utterance and intended
text; HEAR adds acoustic evidence. Each saved utterance score averages the
first three schema-valid ratings.

The comparison covers 460 utterances and 20 systems. **The final HEAR result
uses the MMS+AASIST evidence route for all 130 Wild utterances**, and base
HEAR evidence for the other 330 utterances. The token policy starts at 8,192
and allows 16,384 after a length failure; every checked valid source output
used in the selected result had an 8,192-token budget.

From the repository root, with NumPy and SciPy installed:

```bash
python reproducibility/ttsds2/recompute.py
```

This recomputes system-level and utterance-level correlations from the saved
[predictions](../../evaluation_results/ttsds2/predictions.csv) and
[MOS labels](../../datasets/ttsds2/labels.csv), without model inference.
Pooled system Pearson / Spearman are .660 / .671 for Audio-only and
.806 / .711 for HEAR. See [data acquisition](../../datasets/ttsds2/README.md)
for source instructions.

This is the external naturalness benchmark, distinct from the TTSDS2 metric
baseline on Humanlike-100. The package does not contain an inference runner
or per-item outputs for the separate TTSDS 2.1.1, UTMOS, and UTMOSv2 baselines.
