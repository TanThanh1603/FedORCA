#!/bin/bash
# Downloads the AdaIN weights CCST loads (decoder.pth, vgg_normalised.pth of the pytorch-AdaIN release v0.0.0) into
# data/ccst_weights/ and checks them. Usage (from the repository root): bash scripts/get_ccst_weights.sh
cd "$(dirname "$0")/.." || exit 1
D=data/ccst_weights
mkdir -p "$D"
R=https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0
for f in decoder.pth vgg_normalised.pth; do
  [ -s "$D/$f" ] || curl -fsSL --retry 3 -o "$D/$f" "$R/$f" || exit 1
done
cd "$D" && sha256sum -c - <<'SUMS'
379ca41d59f3a37eed3599bbbc2560c19da5c458870a5ffd3a9dd41aa88f9472  decoder.pth
804ca2835ecf7539f0cd2a7ac3c18ce81e6f8468969ae7117ac0c148d286bb4a  vgg_normalised.pth
SUMS
