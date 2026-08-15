# Third-party notices

HEAR orchestrates the projects below. Their licenses apply to their own code,
models, and data; they do not license HEAR itself. Model weights and the Praat
binary are downloaded or built during setup and are not committed here.

| Component | Upstream and frozen identifier | License / local notice | HEAR use |
|---|---|---|---|
| ECAPA-TDNN | [TaoRuijie/ECAPA-TDNN](https://github.com/TaoRuijie/ECAPA-TDNN); checkpoint SHA-256 `a435faa17622a6bf99db8ec6fb51aafe41eb5396d3d1b837eed7e74af8c5d64f` | MIT; [`LICENSE.md`](code/1_Acoustic_Observation_Extraction/Extraction_tools/ECAPA-TDNN/LICENSE.md) | Speaker-window embeddings and adjacent-window similarity |
| Respiro-en | [model page](https://huggingface.co/DongYANG/Respiro-en), revision `ea478afd15a27ec4f24598cb77dc8199a9bcf35e`; checkpoint SHA-256 `1f4a9b96f96645c480bf0e07b1e18cd68878ac0b4bb5dc920ad93f9b17df858a` | MIT; [`LICENSE`](code/1_Acoustic_Observation_Extraction/Extraction_tools/Respiro-en-main/LICENSE) | Breath cues from standardized, unenhanced audio |
| Wavelet Prosody Toolkit | [asuni/wavelet_prosody_toolkit](https://github.com/asuni/wavelet_prosody_toolkit) | MIT; [`LICENSE.txt`](code/1_Acoustic_Observation_Extraction/Extraction_tools/wavelet_prosody_toolkit-master/LICENSE.txt) | Prosodic stress/boundary observations |
| Praat 6.4.52 | official source tag `v6.4.52`, commit `41f8979e92b476d741999b9924746af8e6f094e1` | GPL-3.0-or-later; built by [`build_praat.sh`](code/scripts/build_praat.sh) | Voice/acoustic observations |
| Whisper Large-v3 | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3), revision `06f233fe06e710322aca913c1bc4249a0d71fce1` | Apache-2.0 | ASR transcript for alignment |
| YAMNet | [TF Hub YAMNet/1](https://tfhub.dev/google/yamnet/1) and [TensorFlow Models source](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) | Apache-2.0 | Frame-level audio-event observations |
| Sidon v0.1 | [sarulab-speech/sidon-v0.1](https://huggingface.co/sarulab-speech/sidon-v0.1), revision `b3b02d8bbd55fdbc410e6e46e76ef95ace4fbf52` | MIT | Auxiliary enhancement used only before ECAPA |
| W2V-BERT 2.0 | [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0), revision `da985ba0987f70aaeb84a80f2851cfac8c697a7b` | MIT | Sidon feature extractor dependency |
| Montreal Forced Aligner | [MontrealCorpusTools/Montreal-Forced-Aligner](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner), release 3.4.1 | MIT; pretrained model terms remain those distributed by MFA | English/Mandarin word alignment |

## Vendored-source provenance

The repository preserves the upstream license files for ECAPA-TDNN, Respiro,
and the Wavelet Prosody Toolkit. The historical archive did not retain the Git
commit IDs from which those three source snapshots were copied. The table
therefore identifies the upstream project and pins every separately downloaded
model artifact by revision and/or SHA-256 without inventing a source revision.
Before a formal archival release, the authors should either recover those three
commit IDs or document the vendored trees as modified snapshots.

Users remain responsible for reviewing all upstream licenses and model terms,
especially when deploying HEAR outside research use.
