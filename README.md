# FedORCA

Code for **FedORCA: Federated domain generalization via orthogonal-shift robust consistency and augmentation**.

In federated domain generalization (FDG), each client holds data of one source domain, and the trained model must work on
a target domain that no client holds. FedORCA changes only the client side and keeps FedAvg aggregation:

- **IIA, inter- and intra-client augmentation**: every image gets a hard view, made of a geometric transform *G* and one
  or two appearance families: colour mixing, amplitude mixing toward the **mean amplitude spectrum** of another client
  (each client shares one spectrum, once, before training), random convolution, and **cue removal** (Gaussian blur,
  posterization, or a Sobel line drawing). The view strength adapts to how hard the views are for the local model.
- **PKC, pretrained knowledge consistency**: distils the ImageNet predictions of the frozen pretrained model (the
  initialization itself) into the local model on clean images. Its weight is set per client and round so that the PKC
  gradient is at most *c* times the clean cross-entropy gradient.
- **AVC, anchored view consistency**: pulls the feature of each hard view toward the feature of its clean image, with a
  stop-gradient on the clean branch (optional component; see the paper).

The repository also contains same-pipeline implementations of the baselines (FedAvg, FedProx, FedSR, GA, FedIIR, CCST,
FedAlign, FedSPA), so every method runs under one protocol.

## Setup

```bash
pip install -r requirements.txt     # torch 2.5.1 + torchvision 0.20.1 (CUDA 12.1 wheels were used for the paper)
```

The experiments in the paper ran on NVIDIA RTX 3090 GPUs (24 GB).

### Data

The datasets are not included. Place them as follows (or pass `--data-root`):

| Dataset | Source | Expected layout |
|---|---|---|
| PACS | [domaingeneralization.github.io](https://domaingeneralization.github.io/#data) | `data/pacs/raw/{photo,art_painting,cartoon,sketch}/<class>/*` |
| Office-Home | [hemanthdv.org/officeHomeDataset](https://www.hemanthdv.org/officeHomeDataset.html) | `data/office_home/{Art,Clipart,Product,Real World}/<class>/*` |
| MiniDomainNet | [DomainNet](http://ai.bu.edu/M3SDA/) images + the MiniDomainNet split lists of [Dassl](https://github.com/KaiyangZhou/Dassl.pytorch/blob/master/DATASETS.md) | `data/domainnet/raw/{clipart,painting,real,sketch}/...` and `data/domainnet/splits_mini/<domain>_{train,test}.txt` |

All images are resized to 224 x 224 and decoded once into a cache; for MiniDomainNet the cache is a memory-mapped file
of about 20 GB in `data/cache/`.

CCST needs the AdaIN weights that the official CCST code loads (`decoder.pth`, `vgg_normalised.pth` of the
[pytorch-AdaIN release v0.0.0](https://github.com/naoto0804/pytorch-AdaIN/releases/tag/v0.0.0)):

```bash
bash scripts/get_ccst_weights.sh    # downloads them into data/ccst_weights/ and checks their SHA-256
```

## Running

```bash
# FedORCA, PACS, MobileNetV3-Large: 4 target domains x seeds 40, 41, 42 -> out/FedORCA/pacs/<run>/
python run_fedorca.py --method fedorca --dataset pacs

# One target domain, one seed
python run_fedorca.py --method fedorca --dataset officehome --target-domain Clipart --seeds 40

# ResNet-18 setting (PACS and Office-Home)
python run_fedorca.py --method fedorca --dataset pacs --backbone resnet18 --optimizer sgd --momentum 0.9 --lr 0.001 \
    --rounds 40 --local-epochs 5
```

`--method` is one of `fedorca fedavg fedprox fedsr ga fediir ccst fedalign fedspa`, and `--dataset` one of
`pacs officehome minidomainnet`. The defaults are the paper setting: MobileNetV3-Large, 10 rounds of 3 local epochs,
Adam with learning rate 1e-3 and a cosine schedule, weight decay 1e-4, batch size 64, two clients per source domain
(6 clients), a 90/10 train / source-validation split with split seed 42, and seeds 40, 41, 42. Every baseline uses the
hyperparameters of its official code or paper; `python run_fedorca.py --help` lists all options.

FedORCA uses one configuration for all datasets and both backbones: lambda_AVC = 2 (`--view-consistency`), T = 2
(`--kd-temperature`), c = 1 (`--kd-autoscale`), s_0 = 0.3 (`--min-strength`); the hardness interval is derived from the
number of classes ((0.7, 0.05) for PACS, (1.50, 0.107) for Office-Home, (1.74, 0.124) for MiniDomainNet). As stated in
the paper, these values were chosen during development using the target accuracy of the leave-one-domain-out folds;
the paper also reports their selection by training-domain validation.

### Reproducing the tables

Each command below runs all target domains and the three seeds; add `--dataset officehome` / `--dataset minidomainnet`
as needed.

| Experiment | Flags |
|---|---|
| Main results (Tables 1-3) | `--method <method>` |
| Baselines + G (Tables 1-3) | `--method {fedavg,ccst,fedalign,fedspa} --train-aug geometric` |
| ResNet-18 (Tables 1-2) | add `--backbone resnet18 --optimizer sgd --momentum 0.9 --lr 0.001 --rounds 40 --local-epochs 5` |
| Ablation (Table 4), row (2) IIA without cue removal | `--method fedorca --no-iia-cue --view-consistency 0 --pretrained-kd off` |
| Ablation, row (3) + cue removal | `--method fedorca --view-consistency 0 --pretrained-kd off` |
| Ablation, row (4) + AVC | `--method fedorca --pretrained-kd off` |
| Ablation, row (5) + PKC (FedORCA) | `--method fedorca` |
| IIA + PKC without AVC (Fig. 2d) | `--method fedorca --view-consistency 0` |
| Module swap (Table 5): AugMix | `--method fedorca --image-aug augmix` |
| Module swap: amplitude family only | `--method fedorca --iia-families 1` |
| Module swap: without the amplitude family | `--method fedorca --iia-families 0,2,3` |
| Number of clients (Fig. 5) | `--method {fedavg,ga,fedsr,fedspa,fedorca} --clients-per-domain {2,4,6,8,10}` |
| Label imbalance (Table 6) | `--method {fedavg,ga,fedsr,fedspa,fedorca} --label-alpha {0.5,0.3,0.1}` |
| Sensitivity (Table 7) | `--method fedorca` with `--kd-autoscale {0.5,2}`, `--view-consistency {1,4}`, or `--kd-temperature {1,4}` |

### Outputs

A run directory holds `launcher.log` (setup, hyperparameters, client partition, per-round log), `config.json`,
`summary.csv` (one row per seed and target) and `summary_mean.csv` (mean and std over seeds). Each fold writes
`seed<k>/<target>/metrics.csv` (per-round losses, source-validation and target accuracy), `result.json` and `last.pt`.

The reported number is the target accuracy after the **last round**. The target domain is never used for gradients,
batch normalization statistics, or checkpoint selection; the per-round target accuracy is logged for monitoring only.

## Tests

```bash
python -m unittest discover -s tests
```

## Third-party code

Files ported from other repositories say in their header what they come from and what was changed. The licence texts
are in `third_party/licenses/`.

| Code | Source | Licence |
|---|---|---|
| AugMix (module-swap view, Table 5) | [google-research/augmix](https://github.com/google-research/augmix) | Apache-2.0 |
| CCST style statistics and style transfer | [JeremyCJM/CCST](https://github.com/JeremyCJM/CCST) | CC0-1.0 |
| AdaIN networks (used by CCST) | [naoto0804/pytorch-AdaIN](https://github.com/naoto0804/pytorch-AdaIN) | MIT |
| FedProx, FedSR, GA, FedIIR, FedAlign, and the online CCST protocol | re-implemented following the code base of [FedAlign](https://github.com/sunnyinAI/FedALign) | none stated upstream |
| FedSPA | re-implemented from the paper (no official code); details not given in the paper follow FedAlign | - |

## Citation

The citation will be added when the paper is published.

## License

Copyright (C) 2026 The FedORCA authors.

This program is free software; you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation; either version 2 of the License, or (at your option) any later
version. This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See `LICENSE` for the full text of the GNU
General Public License, version 2.

Code in `third_party/` keeps the licence of its source (Apache-2.0, MIT, CC0; see `third_party/licenses/`).
