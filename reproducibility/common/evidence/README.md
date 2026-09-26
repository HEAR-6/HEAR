# Paper evidence construction

[stage2_rules.py](stage2_rules.py) maps acoustic measurements to semantic tags
and organizes evidence at global, word, segment, and tool-observation levels.
[build_main_evidence.py](build_main_evidence.py) applies those frozen rules and
the seven recursive field exclusions in [main_field_exclusions.json](main_field_exclusions.json).

```bash
python reproducibility/common/evidence/build_main_evidence.py --input code/example/raw_observation.json --output runtime_data/main_evidence.json
```

The output must be a new file. Supply saved Stage-1 observations for experiment
inputs. This deterministic command does not extract audio features or call a model.
The generic [pipeline](../../../code/README.md) has its own Stage-2 configuration;
the [environment definitions](../../../code/environments/) describe the dependencies.
