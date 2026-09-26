# TTSDS2

This package identifies the paper's 460 evaluated utterances from 20 systems
across Clean, Noisy, Wild, and Kids. [labels.csv](labels.csv) contains each
utterance's human MOS, domain, and system. [manifest.csv](manifest.csv) maps
`sample` to the original audio path and its evaluated file's SHA-256. Join both
files to [predictions](../../evaluation_results/ttsds2/predictions.csv) on `sample`.

## Obtain the original inputs

[ttsds/listening_test](https://huggingface.co/datasets/ttsds/listening_test)
provides the audio and listening-test records under the provider's MIT license.
The evaluated snapshot is `4d4d98f452b17155d8bf9b44a62754407e21dd96`.
Each `audio_path` in the manifest is relative to that repository root. For
example, from the HEAR repository root, download the first listed file with:

```python
import csv
from huggingface_hub import hf_hub_download

with open("datasets/ttsds2/manifest.csv", newline="") as f:
    audio_path = next(csv.DictReader(f))["audio_path"]
path = hf_hub_download(
    repo_id="ttsds/listening_test", repo_type="dataset",
    revision="4d4d98f452b17155d8bf9b44a62754407e21dd96",
    filename=audio_path,
)
```

The provider's `test` split contains rating records, including `mos`, `smos`,
and `cmos`; these are not independent audio counts. The bundled labels are the
evaluated subset's MOS means over unique raters. Use the manifest to reproduce
the 460-utterance subset; do not treat all source rating rows as new utterances.

The separate distributional baseline uses
[ttsds/v2_data](https://huggingface.co/datasets/ttsds/v2_data), revision
`873d63aaa98f1578f69909f2de7818345193469a`; it is not the 460-utterance listening-test subset.
Raw third-party audio is obtained from the provider.

See [results](../../evaluation_results/ttsds2/results.csv) and
[offline recomputation and Wild routing](../../reproducibility/ttsds2/README.md).
