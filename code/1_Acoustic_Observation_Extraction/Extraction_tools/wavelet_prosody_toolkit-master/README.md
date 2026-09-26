# Wavelet Prosody Toolkit for HEAR

This directory contains the prosody-labeling subset of the
[Wavelet Prosody Toolkit](https://github.com/asuni/wavelet_prosody_toolkit).
HEAR Stage 1 uses `wavelet_prosody_toolkit/prosody_labeller.py` with the
aligned speech to produce stress and boundary observations.

Install it through the HEAR [environment setup](../../../README.md#install).
The setup installs this source tree in editable mode in `hear-wavelet`;
the supported command-line entry point is `prosody_labeller`.
The dependency versions used by HEAR are recorded in
[`hear-wavelet.txt`](../../../environments/hear-wavelet.txt).

The upstream MIT [license](LICENSE.txt) is preserved. Source-snapshot
provenance is described in the repository's
[third-party notices](../../../../THIRD_PARTY_NOTICES.md).
