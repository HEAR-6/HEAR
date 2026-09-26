# S2S-Arena

The paper evaluates 314 English-subset response pairs using the four-way
preferences in [TRACE](https://github.com/arjunchandra2/TRACE/tree/9cb2a59bedf3d85bffd1446e1555706805fb3ba0),
commit `9cb2a59bedf3d85bffd1446e1555706805fb3ba0`, `data/s2sarena.json`.
[labels.csv](labels.csv) contains Content, Voice Quality, Paralinguistics, and
Overall labels. [manifest.csv](manifest.csv) maps each `pair_id` to the
instruction and A/B response files, response models, and evaluated WAV hashes.

## Obtain the original inputs

The two audio repositories are:

| Repository | Manifest paths | Provider license |
|---|---|---|
| [FreedomIntelligence/S2S-Arena](https://huggingface.co/datasets/FreedomIntelligence/S2S-Arena) | `instruction_path` | CC-BY-NC-SA-4.0 |
| [FreedomIntelligence/S2S-Arena-output](https://huggingface.co/datasets/FreedomIntelligence/S2S-Arena-output) | `audio_a_path`, `audio_b_path` | Apache-2.0 |

Use `huggingface_hub.hf_hub_download(repo_id=..., repo_type="dataset", filename=...)`
with the repository and corresponding relative path from the manifest. The
TRACE-local `input/` and `output/` prefixes have already been removed. All listed
paths were checked against the providers' current file inventories; the exact
historical audio revisions were not recorded. Hashes identify the files used
in the experiment.

Join labels and predictions on `pair_id`, which is TRACE's `index`, not a row
number in either audio repository. Instruction text is available in the pinned
TRACE metadata. Keep the A/B response order unchanged. The providers' 154
instruction rows and 972 response audio rows do not denote 314 pair labels.

Raw audio and instruction text are obtained from the providers. TRACE's
evaluated snapshot has no root license file; its annotation terms should be
obtained from the TRACE authors separately from the original audio licenses.

See [results](../../evaluation_results/s2sarena/results.csv),
[predictions](../../evaluation_results/s2sarena/predictions.csv), and
[offline recomputation](../../reproducibility/s2sarena/README.md).
