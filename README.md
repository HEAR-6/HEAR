# HEAR

**Human-likeness Evaluation with Acoustic Reasoning for Generative Speech**

Code, data, and saved results for the ICLR 2027 submission.

HEAR is a training-free method with three stages: extract acoustic observations,
organize numerical measurements into evidence, and evaluate the audio with a
task-specific rubric. Humanlike-100 uses an independent overall human-likeness
score and eight diagnostic dimensions. External benchmarks retain their own
naturalness, MOS, and spoken-response preference targets.

## Repository layout

| Directory | Contents |
|---|---|
| [code/](code/README.md) | Three-stage HEAR pipeline, setup, and interface example |
| [datasets/](datasets/README.md) | Audio where included, human labels, manifests, and source instructions |
| [reproducibility/](reproducibility/README.md) | Each experiment's configuration, prompts, and offline statistics |
| [evaluation_results/](evaluation_results/README.md) | Paper tables and saved per-item predictions |

The last three directories use the same dataset names: `humanlike100`,
`speechjudge`, `ttsds2`, `speakbench`, and `s2sarena`. Humanlike-100's baselines
and ablations are grouped inside its reproduction directory. Shared code is
under `reproducibility/common/`.

## Recompute saved results

```bash
python -m pip install -r reproducibility/requirements.txt
python reproducibility/humanlike100/recompute.py
```

The [experiment guide](reproducibility/README.md) lists every command and its
available coverage. These commands use saved predictions without model inference.
[Humanlike-100](datasets/humanlike100/README.md) includes 100 audio files and
ratings from ten annotators; IDs `1_humanlike100` through `100_humanlike100`
match audio filenames, human ratings, and predictions.

## Run HEAR

```bash
cd code
bash scripts/setup_envs.sh
conda activate hear
python hear.py my_batch
```

See [pipeline setup and inputs](code/README.md). The generic pipeline and each
paper experiment have their own documented settings.

[HEAR-HSet](https://huggingface.co/datasets/dinosaaaur/HEAR-HSet) is a separate
speech-generation resource. External benchmark audio and model weights are
obtained from their providers; [third-party notices](THIRD_PARTY_NOTICES.md)
retain the component attributions.
