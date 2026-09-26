# SpeakBench

The paper evaluates 497 pairs using the four-way human preferences published
with [TRACE](https://github.com/arjunchandra2/TRACE/tree/9cb2a59bedf3d85bffd1446e1555706805fb3ba0):
commit `9cb2a59bedf3d85bffd1446e1555706805fb3ba0`, `data/speakbench.json`.
[labels.csv](labels.csv) contains Content, Voice Quality, Paralinguistics, and
Overall labels. [manifest.csv](manifest.csv) preserves the pair/instruction IDs,
response models, and the evaluated WAV hashes. Join predictions on `pair_id`.

## Obtain the original inputs

Use the `train` split of
[potsawee/speakbench-v1-labelled-508](https://huggingface.co/datasets/potsawee/speakbench-v1-labelled-508),
whose provider lists CC-BY-4.0:

```python
from datasets import load_dataset

data = load_dataset("potsawee/speakbench-v1-labelled-508", split="train")
```

Match `i` to the manifest's `pair_id`; check `instruction_ID` against
`instruction_id` and keep `model_a` / `model_b` in order. Read `instruction`,
`audio_a`, `audio_b`, and `instruction_text` from that row. These ID/model/text
joins were checked for all 497 evaluated pairs against the current provider
metadata. The exact historical audio revision was not recorded.

The source has 508 rows. Select the 497 IDs in this package and use its TRACE
labels; the provider's original three-way `label` is a different target.
The [official TRACE instructions](https://github.com/arjunchandra2/TRACE/tree/9cb2a59bedf3d85bffd1446e1555706805fb3ba0#dataset)
also describe audio preparation. SHA-256 values refer to the actual evaluated
local WAV files; re-encoding can change file hashes.

Audio and instruction text are obtained from the provider. TRACE's evaluated
snapshot has no root license file; its annotation terms should be obtained
from the TRACE authors separately from the original audio license.

See [results](../../evaluation_results/speakbench/results.csv),
[predictions](../../evaluation_results/speakbench/predictions.csv), and
[offline recomputation](../../reproducibility/speakbench/README.md).
