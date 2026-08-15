# HEAR

**H**uman-likeness **E**valuation with **A**coustic **R**easoning for
Generative Speech.

This initial release contains the complete runnable HEAR evaluation pipeline.
Validation data and experiment results will be released separately.

| Directory | Contents |
|---|---|
| [`code/`](code/) | Stage 1/2/3 pipeline, environment setup, unified CLI, prompt, and a four-file interface example |

## Start here

For installation and use of the evaluator:

```bash
cd code
bash scripts/setup_envs.sh
conda activate hear

# Put same-basename files under data/audio/my_batch/ and
# data/target_text/my_batch/, then run:
python hear.py my_batch
```

Then follow the complete [`code/README.md`](code/README.md) for Stage 1, Stage
2, and Stage 3 commands. The input/output interfaces are illustrated under
[`code/example/`](code/example/).

## Release status

This commit publishes the evaluator code and reproducible environment files.
It intentionally excludes validation audio, human ratings, per-utterance
predictions, and statistical analyses; those evaluation artifacts will follow
in a separate release. Third-party components and download requirements are
listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

A root software license has not yet been selected, so this repository should
currently be described as a **public code release**, not a licensed open-source
distribution.

## Citation

Please cite the IEEE SLT 2026 paper “HEAR: Human-likeness Evaluation with
Acoustic Reasoning for Generative Speech.” A complete `CITATION.cff` should be
added after the final author list, venue metadata, and persistent paper URL are
confirmed.
