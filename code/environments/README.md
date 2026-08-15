# HEAR environments

Use [`../scripts/setup_envs.sh`](../scripts/setup_envs.sh); do not combine these
files into one environment. The split is required by MFA's compiled stack,
YAMNet/TensorFlow, and the PyTorch/CUDA tools.

| Environment | Role | Definition |
|---|---|---|
| `hear` | Unified dispatcher and Stage 2 | [`hear.txt`](hear.txt) |
| `hear-preprocess` | Conversion, resampling, Librosa/Praat | [`hear-preprocess.txt`](hear-preprocess.txt) |
| `hear-whisper` | Whisper Large-v3 | [`hear-whisper.txt`](hear-whisper.txt) |
| `hear-aligner` | MFA 3.4.1 and EN/ZH models | installed from conda-forge by setup script |
| `hear-wavelet` | Wavelet prosody toolkit | [`hear-wavelet.txt`](hear-wavelet.txt) + vendored editable package |
| `hear-yamnet` | YAMNet/TensorFlow | [`hear-yamnet.txt`](hear-yamnet.txt) |
| `hear-respiro` | Breath detection | [`hear-respiro.txt`](hear-respiro.txt) |
| `hear-sidon` | Speech isolation before ECAPA only | [`hear-sidon.txt`](hear-sidon.txt) |
| `hear-ecapa` | Speaker stability | [`hear-ecapa.txt`](hear-ecapa.txt) |
| `hear-audiollm` | Qwen3-Omni Transformers judge | [`hear-audiollm.txt`](hear-audiollm.txt) |

The package versions are the versions successfully exercised on the reference
Linux/CUDA deployment on 2026-08-12. `setup_envs.sh` runs `pip check` in every environment,
installs the previously missing MFA `seaborn` dependency, and downloads all
four MFA models. The strict runtime check additionally imports required modules,
checks CUDA for GPU stages, checks fixed checkpoint hashes, confirms model
caches, and verifies configured data paths.

```bash
bash scripts/setup_envs.sh
conda activate hear
python scripts/hear.py check
```

This is a Linux/CUDA release path. Windows, macOS, CPU-only execution, and the
removed vLLM prototype are not maintained or represented as validated.
