# One-record Interface Example

This directory contains one compact, non-audio example showing the interfaces
between all three HEAR stages:

```text
code/example/
|-- target_text.txt
|-- raw_observation.json
|-- evidence.json
`-- evaluation_result.json
```

These files illustrate the interfaces between the three HEAR stages. They are
not part of the 100-utterance validation set and must not be used to reproduce
the paper's reported correlations.

The four files share one conceptual sample, but the example audio itself is not
redistributed. They are schema/format examples, not inputs for reproducing the
paper's correlations.

Validate the example and the lossless Stage 1 → Stage 2 retained fields with:

```bash
python scripts/validate_example.py
```

For a local run, put same-basename audio and `.txt` files in one named batch,
then pass that batch name to the simple entry point:

```bash
python hear.py my_batch
```

The default pipeline writes audio, intermediate observations, evidence, and
judge outputs under `code/data/`; runtime artifacts there are ignored by Git.
