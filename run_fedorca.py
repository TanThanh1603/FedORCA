"""FedORCA and the same-pipeline baselines under one leave-one-domain-out protocol. See README.md."""

import argparse
import csv
import hashlib
import json
import logging
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Method presets: FedORCA's configuration (IIA + cue removal + AVC + PKC); every other method runs alone (no FedORCA
# module)
FEDORCA = dict(trifactor=True, iia_cue=True, pretrained_kd="logits", view_consistency=2.0, kd_autoscale=1.0)
ALONE = dict(trifactor=False, iia_cue=False, pretrained_kd="off", view_consistency=0.0, kd_autoscale=0.0)
# IIA hardness band per dataset: the PACS band scaled by ln(classes) / ln(7)
BAND = {"pacs": [0.7, 0.05], "officehome": [1.50, 0.107], "minidomainnet": [1.74, 0.124]}
METHOD_NAMES = {"fedorca": "FedORCA", "fedavg": "FedAvg", "fedprox": "FedProx", "fedsr": "FedSR", "ga": "GA",
                "fediir": "FedIIR", "ccst": "CCST", "fedalign": "FedAlign", "fedspa": "FedSPA"}
PRESETS = {"fedorca": FEDORCA, **{m: ALONE for m in METHOD_NAMES if m != "fedorca"}}
DEFAULT_DATA = {"pacs": ROOT / "data" / "pacs" / "raw", "officehome": ROOT / "data" / "office_home",
                "minidomainnet": ROOT / "data" / "domainnet"}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=tuple(PRESETS), default="fedorca")
    p.add_argument("--dataset", choices=("pacs", "officehome", "minidomainnet"), default="pacs")
    p.add_argument("--data-root")
    p.add_argument("--target-domain", default="all", help="all, one domain, or a comma-separated list (e.g. cartoon,sketch)")
    p.add_argument("--seeds", type=int, nargs="+", default=[40, 41, 42], help="Independent runs, averaged")
    p.add_argument("--split-seed", type=int, default=42, help="Client/validation partition, fixed across runs")
    # Protocol
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--clients-per-domain", type=int, default=2)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--label-alpha", type=float, help="Label-imbalanced clients: per-class Dir(alpha) split of each "
                   "source domain; default off = even split")
    p.add_argument("--image-size", type=int, help="default 224 for every dataset")
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--backbone", choices=("mobilenetv3", "resnet18", "resnet50"), default="mobilenetv3",
                   help="Student (and PKC teacher) architecture")
    p.add_argument("--optimizer", choices=("adam", "sgd"), default="adam",
                   help="Adam (MobileNetV3 setting) or SGD with --momentum (ResNet setting)")
    p.add_argument("--momentum", type=float, default=0.9, help="SGD momentum (--optimizer sgd)")
    # FedORCA modules and losses (None = method preset)
    p.add_argument("--trifactor", action=argparse.BooleanOptionalAction, default=None, help="IIA image-level view")
    p.add_argument("--geometric", action=argparse.BooleanOptionalAction, default=True,
                   help="IIA geometric transform on the view")
    p.add_argument("--hardness", choices=("adaptive", "off"), default="adaptive",
                   help="IIA hardness from the view loss; off = hardness 0")
    p.add_argument("--min-strength", type=float, default=0.3, help="IIA: lower bound of appearance strength")
    p.add_argument("--hardness-band", type=float, nargs=2, metavar=("HIGH", "LOW"),
                   help="IIA: view-CE EMA mapped to hardness 0 at HIGH and 1 at LOW (default per dataset: PACS 0.7 0.05, "
                        "Office-Home 1.50 0.107, MiniDomainNet 1.74 0.124)")
    p.add_argument("--iia-cue", action=argparse.BooleanOptionalAction, default=None, help="IIA cue-removal family")
    p.add_argument("--iia-families", type=lambda s: [int(v) for v in s.split(",")],
                   help="IIA families to draw (0 colour, 1 amplitude, 2 RandConv, 3 cue removal); overrides --iia-cue")
    p.add_argument("--image-aug", choices=("iia", "augmix"), default="iia",
                   help="Image-level view: IIA or AugMix (comparison run)")
    p.add_argument("--pretrained-kd", choices=("off", "logits"),
                   help="PKC: KL toward the frozen ImageNet model's logits")
    p.add_argument("--kd-weight", type=float, default=1.0, help="PKC weight")
    p.add_argument("--kd-temperature", type=float, default=2.0, help="PKC softmax temperature")
    p.add_argument("--kd-autoscale", type=float,
                   help="> 0 = per client and round, the PKC weight is cut so the PKC gradient is at most this times the clean-CE "
                        "gradient (FedORCA default 1, 0 = off)")
    p.add_argument("--view-consistency", type=float, help="AVC weight; 0 = off")
    p.add_argument("--view-consistency-mode", choices=("one-way", "symmetric", "reverse"), default="one-way",
                   help="AVC gradient direction: one-way (clean side detached), symmetric or reverse")
    p.add_argument("--save-rounds", action="store_true",
                   help="Analysis: also save the global model after every round and the last round's client uploads")
    p.add_argument("--save-uploads", action="store_true",
                   help="Analysis (with --save-rounds): save the client uploads of every round, not only the last")
    # Baselines
    p.add_argument("--train-aug", choices=("none", "geometric"), default="none",
                   help="Baselines only: augmentation of every training batch before the method's loss; geometric = "
                        "IIA's transform G (random-resized crop 50-100%% area, rotation within 15 degrees, flip)")
    p.add_argument("--fedalign-lambdas", type=float, nargs=3, default=[0.1, 0.1, 0.1],
                   metavar=("SUPCON", "JS", "CONSISTENCY"),
                   help="FedAlign loss weights (official 0.1 0.1 0.1)")
    p.add_argument("--fedalign-tau", type=float, default=0.1, help="FedAlign SupCon temperature")
    p.add_argument("--fedspa-lambdas", type=float, nargs=3, metavar=("MSE", "SUPCON", "JS"),
                   help="FedSPA loss weights; default = the paper's Table 1 per dataset")
    p.add_argument("--fedspa-alpha", type=float, default=0.1, help="FedSPA Beta(a, a) mixing")
    p.add_argument("--fedspa-tau", type=float, default=0.1, help="FedSPA SupCon temperature")
    p.add_argument("--fedspa-ratio", type=float, default=0.1, help="FedSPA upload ratio r of descriptors per round")
    p.add_argument("--fedspa-pool-size", type=int, default=16, help="FedSPA pooled amplitude size S_pool")
    p.add_argument("--fedprox-mu", type=float, default=0.01, help="FedProx proximal weight mu")
    p.add_argument("--fedsr-l2r", type=float, default=1e-3, help="FedSR L2R (representation norm) weight")
    p.add_argument("--fedsr-cmi", type=float, default=1e-3, help="FedSR CMI (conditional KL) weight")
    p.add_argument("--ga-step-size", type=float, default=1e-3, help="GA step size d of the aggregation weights")
    p.add_argument("--fediir-gamma", type=float, default=5e-4, help="FedIIR gradient-penalty weight")
    p.add_argument("--fediir-ema", type=float, default=0.9, help="FedIIR EMA of the mean classifier gradient")
    p.add_argument("--ccst-k", type=int, default=3, help="CCST: up to K stylised copies per batch")
    p.add_argument("--ccst-upload-ratio", type=float, default=0.5,
                   help="CCST: share of each client's batches in its style bank per round")
    p.add_argument("--ccst-vgg-path", default=str(ROOT / "data" / "ccst_weights" / "vgg_normalised.pth"),
                   help="CCST AdaIN encoder weights (pytorch-AdaIN release v0.0.0)")
    p.add_argument("--ccst-decoder-path", default=str(ROOT / "data" / "ccst_weights" / "decoder.pth"),
                   help="CCST AdaIN decoder weights (pytorch-AdaIN release v0.0.0)")
    p.add_argument("--workers", type=int, default=6, help="Decode workers for the one-time image cache")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-dir")
    p.add_argument("--check-data", action="store_true")
    return p


def resolve(args, parser):
    if args.image_size is None:
        from algorithms.data import IMAGE_SIZE
        args.image_size = IMAGE_SIZE.get(args.dataset, 224)
    explicit = {key for key in PRESETS[args.method] if getattr(args, key) is not None}
    for key, value in PRESETS[args.method].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.hardness_band is None:
        args.hardness_band = list(BAND[args.dataset])
    if args.method != "fedorca":
        if (args.trifactor or args.iia_cue or args.pretrained_kd != "off" or args.view_consistency > 0
                or args.image_aug != "iia" or args.iia_families is not None):
            parser.error(f"--method {args.method} is the method alone: no FedORCA module or loss")
    else:
        # A preset part lapses with its module; asking for it explicitly is an error
        if not args.trifactor and args.iia_cue:
            if "iia_cue" in explicit:
                parser.error("--iia-cue adds an IIA family; needs --trifactor")
            args.iia_cue = False
        if not args.trifactor and args.view_consistency > 0:
            if "view_consistency" in explicit:
                parser.error("--view-consistency needs the IIA view (--trifactor)")
            args.view_consistency = 0.0
    if args.method == "fedorca" and args.train_aug != "none":
        parser.error("--train-aug is for the baselines; FedORCA applies G inside its IIA view (--geometric)")
    if args.method == "fedalign" and (min(args.fedalign_lambdas) < 0 or args.fedalign_tau <= 0):
        parser.error("Need --fedalign-lambdas >= 0 and --fedalign-tau > 0")
    if args.method == "fedspa":
        from algorithms.client.fedspa import LAMBDAS
        args.fedspa_lambdas = list(args.fedspa_lambdas or LAMBDAS[args.dataset])
        if min(args.fedspa_lambdas) < 0 or args.fedspa_alpha <= 0 or args.fedspa_tau <= 0 \
                or not 0 < args.fedspa_ratio <= 1 or args.fedspa_pool_size < 1:
            parser.error("Invalid --fedspa-* value")
    if min(args.fedprox_mu, args.fedsr_l2r, args.fedsr_cmi, args.ga_step_size, args.fediir_gamma) < 0 \
            or not 0 <= args.fediir_ema <= 1 or args.ccst_k < 0 or not 0 < args.ccst_upload_ratio <= 1:
        parser.error("Invalid --fedprox / --fedsr / --ga / --fediir / --ccst value")
    for name in ("rounds", "local_epochs", "batch_size", "clients_per_domain"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.label_alpha is not None and (args.label_alpha <= 0 or args.clients_per_domain < 2):
        parser.error("--label-alpha must be positive and needs at least 2 clients per domain")
    if args.lr <= 0 or not 0 < args.val_fraction < 1:
        parser.error("Invalid lr/val-fraction")
    if not 0 <= args.min_strength <= 1 or not args.hardness_band[0] > args.hardness_band[1] > 0:
        parser.error("Need 0 <= --min-strength <= 1 and --hardness-band HIGH > LOW > 0")
    if args.kd_weight < 0 or args.kd_temperature <= 0 or args.kd_autoscale < 0:
        parser.error("Need --kd-weight >= 0, --kd-temperature > 0 and --kd-autoscale >= 0")
    if args.image_aug != "iia" and not args.trifactor:
        parser.error("--image-aug augmix replaces IIA; it needs the view (--trifactor) on")
    if args.iia_families is not None and (not args.trifactor or not args.iia_families
                                          or any(f not in (0, 1, 2, 3) for f in args.iia_families)):
        parser.error("--iia-families needs IIA and a non-empty subset of 0,1,2,3")
    if args.view_consistency < 0:
        parser.error("--view-consistency must be >= 0")
    if args.view_consistency_mode != "one-way" and args.view_consistency <= 0:
        parser.error("--view-consistency-mode needs --view-consistency > 0")
    if not 0 <= args.momentum < 1:
        parser.error("Need 0 <= --momentum < 1")
    return args


def summarize(rows, targets):
    # Mean and std over seeds per target, plus the average over targets
    out = []
    for target in targets:
        values = [r["final_test_accuracy"] for r in rows if r["target"] == target]
        out.append(dict(target=target, runs=len(values), final_test_mean=statistics.mean(values),
                        final_test_std=statistics.pstdev(values)))
    seeds = sorted({r["seed"] for r in rows})
    averages = [statistics.mean(r["final_test_accuracy"] for r in rows if r["seed"] == s) for s in seeds
                if all(any(r["seed"] == s and r["target"] == t for r in rows) for t in targets)]
    if averages:
        out.append(dict(target="average", runs=len(averages), final_test_mean=statistics.mean(averages),
                        final_test_std=statistics.pstdev(averages)))
    return out


def setup_logger(path):
    # Everything the run reports goes to stdout and to <output>/launcher.log
    logger = logging.getLogger("fedorca")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def header(args, mapping, partitions, device_name, versions, output, command):
    # Experimental setup and method hyperparameters, written at the top of launcher.log
    on = lambda flag: "on" if flag else "off"  # noqa: E731
    backbone = {"mobilenetv3": "MobileNetV3-Large", "resnet18": "ResNet-18", "resnet50": "ResNet-50"}[args.backbone]
    lines = [
        "=" * 78,
        f"launcher | method={args.method} ({METHOD_NAMES[args.method]}) | output={output}",
        f"command: {' '.join(command)}",
        f"environment: {versions} | device={device_name}",
        "-" * 78,
        "EXPERIMENTAL SETUP",
        f"  dataset            : {args.dataset} ({args.num_classes} classes) at {args.data_root}",
        f"  classes            : {mapping}",
        f"  backbone           : {backbone}, ImageNet pretrained={args.pretrained}; "
        + {"mobilenetv3": "1280-d features (Hardswish + dropout 0.2) -> Linear",
           "resnet18": "pooled 512-d features -> Linear", "resnet50": "pooled 2048-d features -> Linear"}[args.backbone],
        f"  clients            : {args.clients_per_domain} per source domain"
        + (f", label-imbalanced (per-class Dir({args.label_alpha}))" if args.label_alpha is not None else "")
        + "; source split "
        f"{1 - args.val_fraction:.0%} train / {args.val_fraction:.0%} pooled validation (split seed {args.split_seed})",
        f"  rounds x epochs    : {args.rounds} x {args.local_epochs}, all clients every round",
        "  optimizer          : "
        + (f"SGD momentum={args.momentum}" if args.optimizer == "sgd" else "Adam")
        + f" lr={args.lr} weight_decay={args.weight_decay}, per-client state; "
        f"cosine per local epoch over {args.rounds * args.local_epochs} epochs",
        f"  batch / image size : {args.batch_size} / Resize(({args.image_size}, {args.image_size}))",
        *(["  train augmentation : geometric G on every training batch (crop 50-100% area, rotation 15 deg, flip)"]
          if args.train_aug != "none" else []),
        "  aggregation        : FedAvg weighted by client images, all tensors incl. BN statistics",
        "  reporting          : target test accuracy after the LAST round; mean +/- std over seeds",
        f"  seeds              : {args.seeds}",
        "-" * 78,
    ]
    # Title and hyperparameters of the method that runs
    lines.append(f"{METHOD_NAMES[args.method].upper()} HYPERPARAMETERS"
                 + (" (one configuration for every dataset)" if args.method == "fedorca" else ""))
    if args.method == "fedorca":
        lines += [
            f"  IIA                : {on(args.trifactor)} | families: colour+grey mix / amplitude mix toward other "
            "clients' MEAN spectrum (phase kept) / RandConv k in {1,3,5,7}"
            + (" / content-cue removal (blur sigma 2-5, posterize 2-4 levels, Sobel line drawing)" if args.iia_cue
               else ""),
            *([f"    H1 geometric     : {on(args.geometric)} | random-resized crop area 0.5-1, aspect 3/4-4/3, "
               "rotation +/-15 deg, horizontal flip (view only)",
               f"    H2 hardness      : {args.hardness} | min strength {args.min_strength}; view-CE EMA band "
               f"{args.hardness_band[0]} -> {args.hardness_band[1]} maps to hardness 0 -> 1 (raises strength floor, "
               "probability of a 2nd family)",
               *(["    comparison view  : " + ("AugMix replaces IIA (GPU port of the official code)"
                                              if args.image_aug == "augmix" else
                                              f"IIA families restricted to {args.iia_families}")]
                 if args.image_aug == "augmix" or args.iia_families else [])]
              if args.trifactor else []),
            "  AVC                : " + (f"weight={args.view_consistency} | " + {
                "one-way": "MSE(f_view, sg(f_clean))", "symmetric": "MSE(f_view, f_clean)",
                "reverse": "MSE(sg(f_view), f_clean)"}[args.view_consistency_mode] if args.view_consistency > 0
                else "off"),
            "  PKC                : " + (
                f"logits | weight={args.kd_weight} temperature={args.kd_temperature}"
                + (f" | autoscale c={args.kd_autoscale} (PKC gradient <= c x clean-CE gradient, per client and round)"
                   if args.kd_autoscale > 0 else "")
                + f" | target: frozen ImageNet {backbone} teacher on the clean images (training only; one model at "
                "inference)" if args.pretrained_kd != "off" else "off"),
            "  loss               : CE(clean)" + (" + CE(view)" if args.trifactor else "")
            + (f" + {args.view_consistency} * AVC" if args.view_consistency > 0 else "")
            + (f" + {args.kd_weight} * PKC" if args.pretrained_kd != "off" else ""),
        ]
    elif args.method == "fedspa":
        lines += [
            f"  loss weights       : (MSE, SupCon, JS) = {args.fedspa_lambdas}",
            f"  mixing             : lambda ~ Beta({args.fedspa_alpha}, {args.fedspa_alpha})",
            f"  SupCon temperature : {args.fedspa_tau}",
            f"  descriptors        : ratio r={args.fedspa_ratio} of each client's images per round; amplitude pooled "
            f"to {args.fedspa_pool_size}x{args.fedspa_pool_size}",
            "  views              : original / spatial / frequency / AGCF-fused (AGCF in training only)",
            "  loss               : mean CE over the 4 views + l1 * MSE + l2 * SupCon + l3 * JS",
        ]
    elif args.method == "fedalign":
        lines += [
            f"  loss weights       : (SupCon, JS, consistency) = {args.fedalign_lambdas}",
            f"  SupCon temperature : {args.fedalign_tau}",
            "  views              : AugMix(MixStyle(x)), chained twice (in-batch MixStyle, torchvision AugMix defaults)",
            "  loss               : CE(clean) + CE(view 1) + CE(view 2) + l3 * MSE + l2 * JS + l1 * SupCon",
        ]
    elif args.method == "fedprox":
        lines += [f"  proximal term      : mu={args.fedprox_mu} (gradient += mu * (w - w_global) after backward)",
                  "  loss               : CE(clean) + mu / 2 * ||w - w_global||^2"]
    elif args.method == "fedsr":
        lines += ["  representation     : z ~ N(mu(x), softplus(sigma(x))) from a linear layer on the backbone output "
                  "(one sample, also at test)",
                  f"  regularisers       : L2R={args.fedsr_l2r} (mean ||z||), CMI={args.fedsr_cmi} "
                  "(KL to the class-conditional r(z | y))",
                  "  loss               : CE(z) + L2R * ||z|| + CMI * KL"]
    elif args.method == "ga":
        lines += [f"  step size          : {args.ga_step_size} x (rounds - r) / rounds / 3 in round r",
                  "  server             : aggregation weights move toward clients with a larger generalization gap "
                  "(aggregated-model loss on the client's training images minus its last-epoch training loss)",
                  "  loss               : CE(clean)"]
    elif args.method == "fediir":
        lines += [f"  penalty            : gamma={args.fediir_gamma}; server EMA {args.fediir_ema} of the mean "
                  "classifier gradient over clients",
                  "  loss               : CE + gamma * ||grad_classifier CE - mean gradient||^2"]
    elif args.method == "ccst":
        lines += ["  style transfer     : AdaIN (VGG-19 relu4-1 encoder + decoder, pytorch-AdaIN weights) toward a "
                  "style of another client: single-image or overall-client style, probability 0.5 each",
                  f"  style bank         : upload ratio {args.ccst_upload_ratio} of each client's batches per round",
                  f"  views              : k ~ U{{0..{args.ccst_k}}} stylised copies of every batch",
                  "  loss               : CE(clean) + sum of CE(stylised)"]
    else:
        lines += ["  none               : plain FedAvg, no augmentation",
                  "  loss               : CE(clean)"]
    lines += ["-" * 78, "CLIENT PARTITION"]
    for target, (clients, validation, test) in partitions.items():
        lines.append(f"  target={target:13s} clients={[(c['domain'], len(c['items'])) for c in clients]} "
                     f"val={len(validation)} test={len(test)}")
    lines.append("=" * 78)
    return lines


def main(argv=None):
    parser = build_parser()
    args = resolve(parser.parse_args(argv), parser)
    if args.method == "ccst" and not all(Path(f).is_file() for f in (args.ccst_vgg_path, args.ccst_decoder_path)):
        parser.error("CCST needs the AdaIN weights: decoder.pth and vgg_normalised.pth from "
                     "github.com/naoto0804/pytorch-AdaIN/releases/tag/v0.0.0 in data/ccst_weights/ "
                     "(bash scripts/get_ccst_weights.sh, or --ccst-vgg-path / --ccst-decoder-path)")
    from algorithms.data import DATASETS, discover, partition
    args.data_root = str(Path(args.data_root or DEFAULT_DATA[args.dataset]).expanduser().resolve())
    try:
        samples, mapping = discover(args.data_root, args.dataset)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.num_classes = len(mapping)
    domains = DATASETS[args.dataset]
    targets = list(domains) if args.target_domain == "all" else args.target_domain.split(",")
    if any(t not in domains for t in targets) or len(set(targets)) != len(targets):
        parser.error(f"--target-domain must be all or a comma-separated subset of {domains}")
    partitions = {t: partition(samples, t, args.clients_per_domain, args.val_fraction, args.split_seed,
                                args.label_alpha)
                  for t in targets}
    if args.check_data:
        for line in header(args, mapping, partitions, "n/a", "n/a", "n/a", sys.argv)[-len(targets) - 2:-1]:
            print(line)
        return []

    import torch
    import torchvision
    from algorithms.data import ImageCache
    from algorithms.server import SERVERS
    device = torch.device(args.device)
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        ROOT / "out" / "FedORCA" / args.dataset / f"{args.method}_{datetime.now():%Y%m%d_%H%M%S}")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.mkdir(parents=True)
    log = setup_logger(output / "launcher.log")
    try:
        command = sys.argv if argv is None else ["run_fedorca.py", *argv]
        versions = f"torch {torch.__version__}, torchvision {torchvision.__version__}"
        device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
        code = {str(p.relative_to(ROOT)): p.read_text()
                for p in [Path(__file__), *sorted((ROOT / "algorithms").rglob("*.py")),
                          *sorted((ROOT / "third_party").rglob("*.py"))]}
        config = dict(vars(args), class_to_idx=mapping, output_dir=str(output), device_name=device_name,
                      protocol=f"{args.backbone}, {args.rounds}x{args.local_epochs}, {args.optimizer} {args.lr} + "
                               f"cosine per epoch, batch {args.batch_size}, {args.clients_per_domain} clients/domain, "
                               "Resize(224,224), FedAvg incl. BN, last-round target test, mean over seeds",
                      torch_version=torch.__version__, torchvision_version=torchvision.__version__,
                      code_fingerprint=hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
                      command=command)
        (output / "config.json").write_text(json.dumps(config, indent=2))
        for line in header(args, mapping, partitions, device_name, versions, output, command):
            log.info(line)
        paths = [path for items in samples.values() for path, _ in items]
        cache = ImageCache(paths, args.image_size, args.workers)
        log.info(f"cached {len(paths)} images at {args.image_size}x{args.image_size}")
        rows = []
        with (output / "summary.csv").open("w", newline="") as handle:
            writer = None
            for seed in args.seeds:
                for target in targets:
                    result = SERVERS[args.method](args, samples, cache, target, output / f"seed{seed}" / target,
                                                  seed, device).run()
                    rows.append(result)
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(result))
                        writer.writeheader()
                    writer.writerow(result)
                    handle.flush()
        table = summarize(rows, targets)
        with (output / "summary_mean.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        log.info("=" * 78)
        log.info(f"FINAL RESULT: {args.method}, target test accuracy after round {args.rounds}, "
                 f"mean +/- std over seeds {args.seeds}")
        for row in table:
            log.info(f"  {row['target']:13s} {row['final_test_mean']:6.2f} +/- {row['final_test_std']:.2f} "
                     f"({row['runs']} runs)")
        log.info("=" * 78)
        return rows
    except BaseException:
        log.exception("run stopped with an error; partial results are in summary.csv and seed*/<target>/")
        raise
    finally:
        for handler in list(log.handlers):
            log.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    main()
