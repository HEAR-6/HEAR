# TRACE

The Humanlike-100 paper baseline uses Gemini-2.5-Flash with text-only TRACE
blueprints and intended text. The executed settings are in
[configuration.json](configuration.json).

```bash
python reproducibility/humanlike100/baselines/trace/recompute.py
```

The command reads [trace.csv](../../../../evaluation_results/humanlike100/predictions/trace.csv)
and the shared [human mean ratings](../../../../datasets/humanlike100/mean_scores.csv).
It reproduces **Pearson .356 / Spearman .333** on 100 utterances.

Each scalar averages the first valid output from each of three scheduled
repeats. The same scalar is correlated with the overall human rating and each
human-rated dimension. Default columns follow the manuscript; `--mapping semantic`
provides the alternative Para/Non mapping. Their correspondence to the annotation
definitions remains to be confirmed.

The executed template is [prompt.txt](prompt.txt). Settings are temperature 0,
top-p 1, 8,192 output tokens, and provider-default thinking. Invalid outputs
were retried without score selection. This package includes saved per-audio means
and offline statistics; individual repeat outputs, feature reconstruction, and
an API inference runner are not included.

SpeakBench and S2S-Arena use a separate Qwen3-Omni-Thinking TRACE baseline;
see [spoken-response evaluation](../../../common/response_preference).
[TRACE](https://github.com/arjunchandra2/TRACE) retains its upstream attribution.
