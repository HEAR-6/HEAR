# Shared spoken-response materials

[SpeakBench](../../speakbench) and [S2S-Arena](../../s2sarena) share the executed
[configuration](configurations.json), [audio-only prompt](audio_only_prompt.py),
and [prompt renderer](render_prompt.py). Dataset-specific HEAR routing is kept
in each dataset's `prompt.py`.

From the repository root:

```bash
python reproducibility/common/response_preference/render_prompt.py --dataset speakbench --condition hear --row row.json
python reproducibility/common/response_preference/render_prompt.py --dataset s2sarena --condition audio_only --row row.json
```

`row.json` supplies `instruction_text`. HEAR additionally requires `evidence_a`
and `evidence_b`, the paths to the two saved evidence JSON files. Model audio
inputs use instruction/A/B order. `--output prompt.txt` writes the constructed
prompt. The renderer reads local evidence and does not call a model or API.

The saved outputs are validated and combined by the
[output contract](output_contract.py) and
[fusion rules](fusion_tables.json).
Recompute both benchmarks from their saved decisions with:

```bash
python reproducibility/common/response_preference/recompute.py
```

`--dataset speakbench` or `--dataset s2sarena` selects one benchmark; the
dataset directories provide equivalent individual entry points. `--labels-root`
overrides the human-label directory, `--data-dir` overrides saved predictions,
and `--output` saves statistics. Decisions are `1`, `2`, `both_good`, or `both_bad`.

S2S-Arena HEAR reuses the same pair's Audio-only Content decision. The final
CSV already contains that value. The complete configuration identifies the
actual 4,096/2,048 token budgets and `reasoning_effort=low` for Gemini.
Model inference and full acoustic-feature reconstruction are outside these
offline entry points.
