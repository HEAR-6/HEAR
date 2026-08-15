# YAMNet Audio Classification (frame-level inference in the HEAR pipeline)

```
YAMNet/
├── scripts/
│   ├── yamnet_infer.py       # Model load and single-file inference (used by infer_dir_frame)
│   └── infer_dir_frame.py    # Batch frame-level CSV (called by pipeline)
├── models/yamnet/yamnet_class_map.csv
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Pipeline Usage

Stage 1 invokes this via `pipeline_tools.json`:

```bash
python scripts/infer_dir_frame.py --data_dir /path/to/wav --topk 5 --output_dir /path/to/out
```

YAMNet weights (~15 MB) are downloaded automatically on first run.
