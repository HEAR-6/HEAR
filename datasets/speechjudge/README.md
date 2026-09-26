# SpeechJudge-Eval

The paper evaluates naturalness preference on 1,000 synthetic-speech pairs.
[labels.csv](labels.csv) contains the human A/B preferences, subset, and language
setting. [manifest.csv](manifest.csv) identifies the evaluated A/B audio files by
SHA-256 and duration. Both files join saved predictions on `pair_id`.

## Obtain the original inputs

Use the `test` split of [RMSnow/SpeechJudge-Data](https://huggingface.co/datasets/RMSnow/SpeechJudge-Data)
at revision `9adfa017dd88b450e437eba7c7a51538e3123a3f`.
The provider lists CC-BY-NC-4.0 and requires accepting its access conditions
before downloading. After obtaining access and configuring Hugging Face login:

```python
from datasets import load_dataset

data = load_dataset(
    "RMSnow/SpeechJudge-Data", split="test",
    revision="9adfa017dd88b450e437eba7c7a51538e3123a3f",
)
```

Match the upstream `index` to `pair_id`, keeping the original A/B order:
`audioA` is A, `audioB` is B, and `target_text` is their synthesis text.
The benchmark target is `naturalness_label`; these labels do not measure
Humanlike-100's eight dimensions. Audio and target text are obtained from the
provider rather than bundled here.

See [results](../../evaluation_results/speechjudge/results.csv),
[predictions](../../evaluation_results/speechjudge/predictions.csv), and
[offline recomputation](../../reproducibility/speechjudge/README.md).
