import csv
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

import algorithms.data as fdata
from algorithms.augment import HardnessController, affine_view, geometric, trifactor_v2
from algorithms.client.fedavg import FedAvgClient, make_optimizer
from algorithms.data import DATASETS, discover, partition
from algorithms.model import FedORCANet, PretrainedTeacher, pretrained_kd
from algorithms.server import SERVERS
from algorithms.server.fedavg import accumulate
from run_fedorca import METHOD_NAMES, PRESETS, build_parser, main, resolve


def fixture(root, images=12):
    for domain in DATASETS["pacs"]:
        for label in range(7):
            folder = root / domain / f"class_{label}"
            folder.mkdir(parents=True)
            for i in range(images):
                colour = (20 + label * 30, 15 + 10 * i, 60 + 40 * DATASETS["pacs"].index(domain))
                Image.new("RGB", (40, 36), colour).save(folder / f"{i}.png")


class TinyNet(nn.Module):
    def __init__(self, num_classes, pretrained=True, backbone="mobilenetv3"):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU())
        self.block = nn.Conv2d(4, 4, 3, padding=1)
        self.head = nn.Linear(4, 8)
        self.classifier = nn.Linear(8, num_classes)


    def base(self, x):
        return self.head(self.block(self.stem(x)).mean((2, 3)))


    def forward(self, x):
        features = self.base(x)
        return self.classifier(features), features


def _official_ccst_calc_mean_std(feat, eps=1e-5):
    """Verbatim copy of calc_mean_std in style_transfer/AdaIN/function.py of github.com/JeremyCJM/CCST (CC0-1.0)."""
    size = feat.size()
    assert (len(size) == 4)
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std


def _official_ccst_adain(content_feat, style_stat):
    """Verbatim copy of adaIN_StyleStat_ContentFeat in CCST's function.py."""
    size = content_feat.size()
    style_mean, style_std = style_stat
    content_mean, content_std = _official_ccst_calc_mean_std(content_feat)
    normalized_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized_feat * style_std.expand(size) + style_mean.expand(size)


def _official_ccst_style(feats):
    """CCST's style of a set of VGG features: calc_sum per batch, summed, then mean / std as in
    mean_std_computation_effcientMem.py (overall) and CCST_SingleStyleTransfer.py (one image), verbatim."""
    def calc_sum(feat):
        feat = feat.detach()
        size = feat.shape
        assert (len(size) == 4)
        N, C, H, W = size
        count = N * H * W
        feat = feat.swapaxes(1, 0)
        feat_sum = feat.reshape(C, -1).sum(axis=1).reshape(1, C, 1, 1)
        feat_square = feat ** 2
        feat_square_sum = feat_square.reshape(C, -1).sum(axis=1).reshape(1, C, 1, 1)
        return feat_sum, feat_square_sum, count
    all_feat_sum, all_feat_square_sum, all_count = 0, 0, 0
    for feat in feats:
        feat_sum, feat_square_sum, count = calc_sum(feat)
        all_feat_sum += feat_sum
        all_feat_square_sum += feat_square_sum
        all_count += count
    feat_mean = all_feat_sum / float(all_count)
    feat_var = all_feat_square_sum / float(all_count) - feat_mean ** 2
    feat_std = torch.sqrt(feat_var + 1e-5)
    return feat_mean, feat_std


class TinyTeacher(nn.Module):
    """Stands in for PretrainedTeacher: frozen 8-d features (TinyNet's feature size) and 10 'ImageNet' logits."""

    def __init__(self, pretrained=True, backbone="mobilenetv3"):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 8, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(8, 10)
        self.requires_grad_(False)

    @property
    def imagenet_head(self):
        return self.head

    @torch.no_grad()
    def forward(self, x):
        features = self.body(x)
        return features, self.head(features)


class DataTests(unittest.TestCase):
    def test_fedalign_partition_two_clients_per_domain(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture(Path(temp))
            samples, mapping = discover(temp, "pacs")
            clients, validation, test = partition(samples, "photo", 2, .1, 42)
            self.assertEqual(len(clients), 6)
            self.assertEqual([c["domain"] for c in clients], ["art_painting"] * 2 + ["cartoon"] * 2 + ["sketch"] * 2)
            self.assertEqual(len(test), 84)
            self.assertTrue(all("photo" in p for p, _ in test))
            self.assertFalse(any("photo" in p for c in clients for p, _ in c["items"]))
            self.assertEqual(len(validation), 3 * (84 - int(84 * .9)))
            self.assertEqual(sum(len(c["items"]) for c in clients), 3 * int(84 * .9))
            again, _, _ = partition(samples, "photo", 2, .1, 42)
            self.assertEqual(clients, again)

    def test_label_imbalanced_partition_only_moves_images_between_a_domains_clients(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture(Path(temp))
            samples, _ = discover(temp, "pacs")
            even, validation, test = partition(samples, "photo", 2, .1, 42)
            skewed, skewed_validation, skewed_test = partition(samples, "photo", 2, .1, 42, label_alpha=.1)
            self.assertEqual((validation, test), (skewed_validation, skewed_test))
            self.assertEqual([c["domain"] for c in skewed], [c["domain"] for c in even])
            self.assertTrue(all(len(c["items"]) >= 10 for c in skewed))

            def spread(clients):  # mean total-variation distance between the label histograms of a domain's 2 clients
                total = 0.0
                for k in range(0, len(clients), 2):
                    self.assertEqual(sorted(clients[k]["items"] + clients[k + 1]["items"]),
                                     sorted(even[k]["items"] + even[k + 1]["items"]))
                    a, b = ([label for _, label in clients[j]["items"]] for j in (k, k + 1))
                    total += .5 * sum(abs(a.count(c) / len(a) - b.count(c) / len(b)) for c in range(7))
                return total / (len(clients) // 2)

            self.assertGreater(spread(skewed), spread(even) + .3)
            self.assertEqual(skewed, partition(samples, "photo", 2, .1, 42, label_alpha=.1)[0])

    def test_officehome_real_world_folder_with_space(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for domain in ("Art", "Clipart", "Product", "Real World"):
                for name in ("Alarm_Clock", "Bike"):
                    folder = root / domain / name
                    folder.mkdir(parents=True)
                    Image.new("RGB", (8, 8)).save(folder / "1.jpg")
            samples, mapping = discover(root, "officehome")
            self.assertEqual(list(samples), ["Art", "Clipart", "Product", "Real_World"])
            self.assertEqual(mapping, {"Alarm_Clock": 0, "Bike": 1})
            self.assertTrue(samples["Real_World"][0][0].endswith("Real World/Alarm_Clock/1.jpg"))

    def test_minidomainnet_split_lists_are_merged_and_labelled(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "splits_mini").mkdir()
            for domain in DATASETS["minidomainnet"]:
                for part, files in (("train", (0, 1, 2)), ("test", (3,))):
                    lines = []
                    for label, name in enumerate(("aircraft_carrier", "zebra")):
                        folder = root / "raw" / domain / name
                        folder.mkdir(parents=True, exist_ok=True)
                        for i in files:
                            Image.new("RGB", (20, 14), (label * 90, i * 40, 7)).save(folder / f"{domain}_{i}.jpg")
                            lines.append(f"{domain}/{name}/{domain}_{i}.jpg {label}")
                    (root / "splits_mini" / f"{domain}_{part}.txt").write_text("\n".join(lines) + "\n")
            samples, mapping = discover(root, "minidomainnet")
            self.assertEqual(list(samples), ["clipart", "painting", "real", "sketch"])
            self.assertEqual(mapping, {"aircraft_carrier": 0, "zebra": 1})
            self.assertEqual(len(samples["real"]), 8)  # train (3 per class) + test (1 per class), as in FedAlign
            self.assertTrue(samples["sketch"][0][0].endswith("raw/sketch/aircraft_carrier/sketch_0.jpg"))
            clients, validation, test = partition(samples, "real", 2, .1, 42)
            self.assertEqual(len(test), 8)
            self.assertEqual(len(clients), 6)
            self.assertEqual(resolve(build_parser().parse_args(["--dataset", "minidomainnet"]), build_parser()).image_size,
                             224)  # FedSPA section 4.3: every dataset at 224 x 224
            self.assertEqual(resolve(build_parser().parse_args([]), build_parser()).image_size, 224)
            self.assertEqual(resolve(build_parser().parse_args(["--dataset", "minidomainnet", "--method", "fedspa"]),
                                     build_parser()).fedspa_lambdas, [0.2, 0.1, 0.1])
            (root / "raw" / "painting" / "zebra" / "painting_3.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                discover(root, "minidomainnet")

    def test_image_cache_is_unchanged_by_preallocation(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture(Path(temp), images=5)
            samples, _ = discover(temp, "pacs")
            paths = [path for items in samples.values() for path, _ in items]
            cache = fdata.ImageCache(paths, 24, workers=0)
            reference = torch.cat(list(torch.utils.data.DataLoader(fdata._Decode(paths, 24), batch_size=64)))
            self.assertTrue(torch.equal(cache.images, reference))
            self.assertEqual(cache.images.is_pinned(), torch.cuda.is_available())

    def test_disk_image_cache_equals_the_ram_cache_and_is_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture(Path(temp), images=5)
            samples, _ = discover(temp, "pacs")
            paths = [path for items in samples.values() for path, _ in items]
            ram = fdata.ImageCache(paths, 24, workers=0)
            with patch.object(fdata.ImageCache, "RAM_LIMIT", 0):
                disk = fdata.ImageCache(paths, 24, workers=0, cache_dir=Path(temp) / "cache")
                files = sorted(p.name for p in (Path(temp) / "cache").iterdir())
                self.assertTrue(any(f.endswith(".u8") for f in files) and any(f.endswith(".done") for f in files))
                self.assertFalse(any(f.endswith(".partial") for f in files))
                self.assertTrue(torch.equal(disk.images, ram.images))
                index = disk.indices([(paths[3], 0), (paths[0], 0)])
                self.assertTrue(torch.equal(disk.batch(index, "cpu"), ram.batch(index, "cpu")))
                with patch.object(fdata.ImageCache, "_fill", side_effect=AssertionError("decoded again")):
                    again = fdata.ImageCache(paths, 24, workers=0, cache_dir=Path(temp) / "cache")
                self.assertTrue(torch.equal(again.images, ram.images))


class AugmentV2Tests(unittest.TestCase):
    def test_affine_identity_and_flip(self):
        x = torch.rand(2, 3, 16, 16)
        one, zero = torch.ones(2), torch.zeros(2)
        self.assertTrue(torch.allclose(affine_view(x, one, one, zero, zero, zero, one), x, atol=1e-5))
        self.assertTrue(torch.allclose(affine_view(x, one, one, zero, zero, zero, -one), x.flip(3), atol=1e-5))
        g = geometric(x, torch.Generator().manual_seed(0))
        self.assertEqual(g.shape, x.shape)
        self.assertTrue(torch.equal(g, geometric(x, torch.Generator().manual_seed(0))))

    def test_v2_view_is_deterministic_bounded_and_does_not_touch_input(self):
        x = torch.rand(16, 3, 16, 16)
        keep = x.clone()
        spectra = torch.fft.fft2(torch.rand(3, 3, 16, 16)).abs()
        a = trifactor_v2(x, spectra, torch.Generator().manual_seed(1), 0.5, use_geometric=False)
        b = trifactor_v2(x, spectra, torch.Generator().manual_seed(1), 0.5, use_geometric=False)
        self.assertTrue(torch.equal(a, b) and torch.equal(x, keep))
        self.assertTrue(float(a.min()) >= 0 and float(a.max()) <= 1)
        self.assertEqual(trifactor_v2(x, None, torch.Generator().manual_seed(1), 1.0).shape, x.shape)

    def test_hardness_momentum_is_per_32_images(self):
        from types import SimpleNamespace
        self.assertEqual(0.98 ** (32 / 32), 0.98)  # batch 32 keeps the old controller exactly
        args = SimpleNamespace(batch_size=64, hardness_band=[0.7, 0.05])
        controller = HardnessController(*args.hardness_band, momentum=0.98 ** (args.batch_size / 32))
        self.assertAlmostEqual(controller.momentum, 0.98 ** 2)

    def test_hardness_increases_view_distortion(self):
        x = torch.rand(256, 3, 16, 16)
        spectra = torch.fft.fft2(torch.rand(3, 3, 16, 16)).abs()
        easy = (trifactor_v2(x, spectra, torch.Generator().manual_seed(2), 0.0, use_geometric=False) - x).abs().mean()
        hard = (trifactor_v2(x, spectra, torch.Generator().manual_seed(2), 1.0, use_geometric=False) - x).abs().mean()
        self.assertGreater(float(hard), float(easy))

    def test_controller_follows_view_loss(self):
        control = HardnessController(high=0.7, low=0.05, momentum=0.5)
        self.assertEqual(control.level, 0.0)
        for _ in range(30):
            control.update(0.01)
        self.assertAlmostEqual(control.level, 1.0)
        for _ in range(30):
            control.update(2.0)
        self.assertAlmostEqual(control.level, 0.0)


class CueFamilyTests(unittest.TestCase):
    def test_cue_removal_is_bounded_deterministic_and_removes_detail(self):
        from algorithms.augment import cue_removal
        x = torch.rand(12, 3, 32, 32)
        a = cue_removal(x, torch.Generator().manual_seed(3))
        b = cue_removal(x, torch.Generator().manual_seed(3))
        self.assertEqual(a.shape, x.shape)
        self.assertTrue(torch.equal(a, b))
        self.assertGreaterEqual(float(a.min()), -1e-6)
        self.assertLessEqual(float(a.max()), 1 + 1e-6)
        self.assertNotEqual(float((a - x).abs().sum()), 0.0)
        # the blur and posterize operations remove fine detail (pixel-to-pixel differences) from a noise image
        from algorithms.augment import _gaussian_blur
        detail = lambda t: float((t[..., 1:] - t[..., :-1]).abs().mean())  # noqa: E731
        self.assertLess(detail(_gaussian_blur(x, 2.0)), 0.2 * detail(x))

    def test_cue_family_is_drawn_only_when_enabled(self):
        x = torch.rand(16, 3, 32, 32)
        spectra = torch.rand(2, 3, 32, 32)
        off = trifactor_v2(x, spectra, torch.Generator().manual_seed(0), 0.5)
        off_again = trifactor_v2(x, spectra, torch.Generator().manual_seed(0), 0.5, cue=False)
        on = trifactor_v2(x, spectra, torch.Generator().manual_seed(0), 0.5, cue=True)
        self.assertTrue(torch.equal(off, off_again))
        self.assertFalse(torch.equal(off, on))
        self.assertGreaterEqual(float(on.min()), 0.0)
        self.assertLessEqual(float(on.max()), 1.0)


class ResNetSettingTests(unittest.TestCase):
    def test_resnet_student_teacher_and_kd(self):
        torch.manual_seed(0)
        for backbone, dim in (("resnet18", 512), ("resnet50", 2048)):
            model = FedORCANet(7, pretrained=False, backbone=backbone).eval()
            teacher = PretrainedTeacher(pretrained=False, backbone=backbone)
            x = torch.rand(2, 3, 64, 64)
            logits, features = model(x)
            self.assertEqual((tuple(logits.shape), tuple(features.shape)), ((2, 7), (2, dim)))
            t_features, t_logits = teacher(x)
            self.assertEqual((tuple(t_features.shape), tuple(t_logits.shape)), ((2, dim), (2, 1000)))
            self.assertTrue(torch.allclose(teacher.imagenet_head(t_features), t_logits))
            self.assertTrue(torch.isfinite(pretrained_kd(features, teacher, x, 2.0)))

    def test_sgd_optimizer_and_resnet_flags(self):
        parser = build_parser()
        args = resolve(parser.parse_args(["--backbone", "resnet18", "--optimizer", "sgd"]), parser)
        optimizer = make_optimizer([nn.Parameter(torch.zeros(3))], args)
        self.assertIsInstance(optimizer, torch.optim.SGD)
        self.assertEqual(optimizer.defaults["momentum"], 0.9)
        self.assertIsInstance(make_optimizer([nn.Parameter(torch.zeros(3))], resolve(parser.parse_args([]), parser)),
                              torch.optim.Adam)
        for bad in (["--optimizer", "sgd", "--momentum", "1.5"],):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                resolve(parser.parse_args(bad), parser)


class ComparisonAugmentationTests(unittest.TestCase):
    def test_iia_family_subset_and_augmix(self):
        from third_party.augmix_gpu import augmix_view
        x = torch.rand(6, 3, 32, 32)
        spectra = torch.rand(2, 3, 32, 32) * 10
        one = trifactor_v2(x, spectra, torch.Generator().manual_seed(0), 1.0, families=[1])
        self.assertEqual(one.shape, x.shape)
        self.assertTrue(bool((one >= 0).all() and (one <= 1).all()))
        default = trifactor_v2(x, spectra, torch.Generator().manual_seed(0), 1.0)
        self.assertFalse(torch.allclose(one, default))
        from third_party import augmix_official
        self.assertEqual([op.__name__ for op in augmix_official.augmentations],
                         ["autocontrast", "equalize", "posterize", "rotate", "solarize", "shear_x", "shear_y",
                          "translate_x", "translate_y"])  # official default: no ImageNet-C operations
        mixed = augmix_view(x, torch.Generator().manual_seed(0))
        self.assertEqual(mixed.shape, x.shape)
        self.assertTrue(bool((mixed >= 0).all() and (mixed <= 1).all()))
        self.assertFalse(torch.allclose(mixed, x))


class PretrainedKDTests(unittest.TestCase):

    def test_zero_when_student_matches_teacher_and_positive_otherwise(self):
        torch.manual_seed(0)
        teacher = TinyTeacher()
        x = torch.rand(6, 3, 8, 8)
        same, _ = teacher(x)
        self.assertAlmostEqual(float(pretrained_kd(same, teacher, x, 2.0)), 0.0, places=5)
        other = same + torch.randn_like(same)
        self.assertGreater(float(pretrained_kd(other, teacher, x, 2.0)), 0.0)

    def test_precomputed_targets_match(self):
        torch.manual_seed(0)
        teacher = TinyTeacher()
        x = torch.rand(6, 3, 8, 8)
        clean, _ = teacher(x)
        student = clean + torch.randn_like(clean)
        targets = teacher(x)
        self.assertAlmostEqual(float(pretrained_kd(student, teacher, x, 2.0, targets)),
                               float(pretrained_kd(student, teacher, x, 2.0)), places=6)
        self.assertAlmostEqual(float(pretrained_kd(clean, teacher, None, 2.0, targets)), 0.0, places=5)

    def test_gradient_reaches_student_features_only(self):
        teacher = TinyTeacher()
        x = torch.rand(4, 3, 8, 8)
        student = (teacher(x)[0] + 0.5).requires_grad_(True)
        pretrained_kd(student, teacher, x, 2.0).backward()
        self.assertIsNotNone(student.grad)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))


class FedSPATests(unittest.TestCase):
    def test_views_reduce_to_the_image_without_mixing(self):
        from algorithms.client.fedspa import frequency_view, spatial_view
        torch.manual_seed(0)
        x = torch.randn(3, 3, 16, 16)
        same = spatial_view(x, torch.randn(3, 3), torch.rand(3, 3) + 0.5, torch.ones(3))
        self.assertTrue(torch.allclose(same, x, atol=1e-4))
        self.assertTrue(torch.allclose(frequency_view(x, torch.rand(3, 3, 4, 4), torch.zeros(3)), x, atol=1e-4))
        # Full mixing takes the reference statistics; the frequency view keeps the shape and the image's phase.
        moved = spatial_view(x, torch.full((3, 3), 2.0), torch.full((3, 3), 0.5), torch.zeros(3))
        self.assertTrue(torch.allclose(moved.mean((2, 3)), torch.full((3, 3), 2.0), atol=1e-4))
        mixed = frequency_view(x, torch.rand(3, 3, 4, 4), torch.ones(3))
        self.assertEqual(mixed.shape, x.shape)
        self.assertFalse(torch.allclose(mixed, x, atol=1e-3))

    def test_descriptors_cover_the_upload_ratio(self):
        from algorithms.client.fedspa import client_descriptors
        cache = type("Cache", (), {"batch": staticmethod(lambda idx, device: torch.rand(len(idx), 3, 16, 16))})()
        mu, sigma, amplitude = client_descriptors(cache, torch.arange(50), "cpu", 0.1, 4, torch.Generator().manual_seed(0))
        self.assertEqual((mu.shape, sigma.shape, amplitude.shape), ((5, 3), (5, 3), (5, 3, 4, 4)))
        self.assertTrue(bool((sigma > 0).all()))

    def test_agcf_starts_as_identity_and_loss_trains_it(self):
        from algorithms.client.fedspa import attach_agcf, fedspa_loss
        torch.manual_seed(0)
        model = attach_agcf(TinyNet(7))
        f, g = torch.randn(4, 8), torch.randn(4, 8)
        self.assertTrue(torch.equal(model.agcf_spa(f, g), f))
        x, y = torch.rand(6, 3, 16, 16), torch.tensor([0, 1, 2, 0, 1, 2])
        pool = (torch.randn(5, 3), torch.rand(5, 3) + 0.5, torch.rand(5, 3, 4, 4))
        loss, parts = fedspa_loss(model, x, y, pool, (1.0, 1.5, 1.5), 0.1, 0.1, torch.Generator().manual_seed(1))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.agcf_spa.gamma.grad)
        self.assertTrue(all(float(v) >= 0 for k, v in parts.items() if k != "supcon"))


class _ListCache:
    """Image cache stand-in over a tensor of images."""

    def __init__(self, images):
        self.images = images

    def batch(self, indices, device):
        return self.images[indices].to(device)


def _baseline_args(**extra):
    from types import SimpleNamespace
    return SimpleNamespace(optimizer="adam", lr=1e-2, weight_decay=1e-4, momentum=0.9, rounds=2, local_epochs=2,
                           batch_size=4, **extra)


def _baseline_client(cls, args, images, labels, model):
    data = dict(domain="d", indices=torch.arange(len(images)), labels=labels)
    return cls(args, 0, data, model, _ListCache(images), "cpu")


def _reference_optimizer(model, args):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.rounds * args.local_epochs)


class CCSTTests(unittest.TestCase):
    def test_styles_and_adain_match_the_official_ccst_code(self):
        from algorithms.client.ccst import client_styles
        from third_party.adain import adain_style_stat, calc_mean_std
        torch.manual_seed(0)
        feat = torch.rand(3, 5, 4, 4) * 3
        for a, b in zip(calc_mean_std(feat), _official_ccst_calc_mean_std(feat)):
            self.assertTrue(torch.equal(a, b))
        style = (torch.rand(3, 5, 1, 1), torch.rand(3, 5, 1, 1) + 0.5)
        self.assertTrue(torch.equal(adain_style_stat(feat, style), _official_ccst_adain(feat, style)))
        encoder = nn.Sequential(nn.Conv2d(3, 5, 3, padding=1), nn.ReLU())
        batches = [torch.rand(4, 3, 6, 6), torch.rand(3, 3, 6, 6)]
        (single_mean, single_std), (overall_mean, overall_std) = client_styles(encoder, batches)
        with torch.no_grad():
            feats = [encoder(b) for b in batches]
        expected = [_official_ccst_style([f[i:i + 1]]) for f in feats for i in range(len(f))]
        self.assertEqual(single_mean.shape, (7, 5, 1, 1))
        self.assertTrue(torch.allclose(single_mean, torch.cat([m for m, _ in expected]), atol=1e-5))
        self.assertTrue(torch.allclose(single_std, torch.cat([s for _, s in expected]), atol=1e-5))
        mean, std = _official_ccst_style(feats)
        self.assertTrue(torch.allclose(overall_mean, mean, atol=1e-5))
        self.assertTrue(torch.allclose(overall_std, std, atol=1e-5))

    def test_style_transfer_sampling_follows_the_fedalign_client(self):
        from algorithms.client.ccst import style_transfer
        torch.manual_seed(0)
        encoder = nn.Sequential(nn.Conv2d(3, 5, 3, padding=1), nn.ReLU())
        decoder = nn.Conv2d(5, 3, 3, padding=1)
        x = torch.rand(4, 3, 6, 6)
        single = (torch.rand(6, 5, 1, 1), torch.rand(6, 5, 1, 1) + 0.5)
        overall = (torch.rand(2, 5, 1, 1), torch.rand(2, 5, 1, 1) + 0.5)
        for seed in range(6):
            random.seed(seed)
            torch.manual_seed(seed)
            out = style_transfer(encoder, decoder, x, (single, overall))
            random.seed(seed)
            torch.manual_seed(seed)
            # Official CCSTClient.style_transfer: bank by random.uniform, randint if the bank is smaller than the batch
            mu, std = single if random.uniform(0, 1) < 0.5 else overall
            indices = torch.randint(0, len(mu), (4,)) if 4 > len(mu) else torch.randperm(len(mu))[:4]
            with torch.no_grad():
                expected = decoder(_official_ccst_adain(encoder(x), (mu[indices], std[indices]))).clamp(0, 1)
            self.assertTrue(torch.allclose(out, expected, atol=1e-6))
            self.assertTrue(out.min() >= 0 and out.max() <= 1)

    def test_bank_uses_the_official_share_of_batches(self):
        from types import SimpleNamespace
        from algorithms.server.ccst import CCSTServer
        server = CCSTServer.__new__(CCSTServer)
        server.cache, server.device, server.generator = _ListCache(torch.rand(48, 3, 4, 4)), "cpu", torch.Generator()
        for size, ratio in ((48, 0.5), (12, 0.5), (48, 0.3), (48, 1.0)):
            server.args = SimpleNamespace(batch_size=4, ccst_upload_ratio=ratio)
            client = SimpleNamespace(size=size, indices=torch.arange(size), name="c")
            total = -(-size // 4)
            official = 0
            for enu in range(total):  # official compute_statistic: break when enu + 1 >= total_batches * ratio
                if enu + 1 >= total * ratio:
                    break
                official += 1
            self.assertEqual(len(list(server.bank_batches(client))), official)
        server.args = SimpleNamespace(batch_size=4, ccst_upload_ratio=0.5)
        with self.assertRaises(RuntimeError):
            server.bank_batches(SimpleNamespace(size=8, indices=torch.arange(8), name="c"))

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "data/ccst_weights/decoder.pth").is_file(),
                         "AdaIN weights not downloaded")
    def test_released_adain_weights_load_and_stylise(self):
        from algorithms.client.ccst import client_styles, style_transfer
        from third_party.adain import load_adain
        weights = Path(__file__).resolve().parents[1] / "data/ccst_weights"
        vgg, decoder = load_adain(weights / "vgg_normalised.pth", weights / "decoder.pth")
        x = torch.rand(2, 3, 32, 32)
        with torch.no_grad():
            self.assertEqual(vgg(x).shape, (2, 512, 4, 4))
        banks = client_styles(vgg, [torch.rand(3, 3, 32, 32)])
        out = style_transfer(vgg, decoder, x, banks)
        self.assertEqual(out.shape, x.shape)
        self.assertFalse(any(p.requires_grad for p in [*vgg.parameters(), *decoder.parameters()]))


class FedAvgTests(unittest.TestCase):
    def test_weighted_floats_and_max_counters(self):
        total = {}
        accumulate(total, {"w": torch.tensor([2.]), "n": torch.tensor(3)}, .25)
        accumulate(total, {"w": torch.tensor([6.]), "n": torch.tensor(7)}, .75)
        self.assertEqual(float(total["w"]), 5.0)
        self.assertEqual(int(total["n"]), 7)

    def test_train_aug_is_off_by_default_and_baselines_only(self):
        parser = build_parser()
        self.assertEqual(resolve(parser.parse_args(["--method", "fedavg"]), parser).train_aug, "none")
        self.assertEqual(resolve(parser.parse_args(["--method", "fedspa", "--train-aug", "geometric"]), parser).train_aug,
                         "geometric")
        with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            resolve(parser.parse_args(["--method", "fedorca", "--train-aug", "geometric"]), parser)

    def test_train_aug_geometric_feeds_g_of_the_batch_to_the_loss(self):
        from types import SimpleNamespace
        images = torch.rand(8, 3, 16, 16)
        cache = type("Cache", (), {"batch": staticmethod(lambda idx, device: images[idx])})()
        data = dict(domain="photo", indices=torch.arange(8), labels=torch.zeros(8, dtype=torch.long))

        def inputs(train_aug):
            seen = []

            class Capture(FedAvgClient):
                def loss(self, model, x, y, **context):
                    seen.append(x.clone())
                    return super().loss(model, x, y, **context)

            args = SimpleNamespace(batch_size=8, local_epochs=1, rounds=1, lr=1e-3, weight_decay=0.0, optimizer="adam",
                                   train_aug=train_aug)
            model = TinyNet(3)
            client = Capture(args, 0, data, model, cache, "cpu")
            client.train(model, cache, (torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)))
            return seen[0]

        order = torch.randperm(8, generator=torch.Generator().manual_seed(0))  # the batch order random_batches draws
        clean = inputs("none")
        self.assertTrue(torch.equal(clean, images[order]))
        self.assertTrue(torch.allclose(inputs("geometric"), geometric(clean, torch.Generator().manual_seed(1))))
        self.assertFalse(torch.allclose(inputs("geometric"), clean))


def _random_adain(vgg_path, decoder_path):
    from third_party.adain import build_decoder, build_vgg
    vgg, decoder = build_vgg()[:31], build_decoder()
    for net in (vgg, decoder):
        net.requires_grad_(False)
        net.eval()
    return vgg, decoder


class RunnerTests(unittest.TestCase):
    def run_cli(self, root, method, extra=()):
        seen, caches = set(), []
        original = FedAvgClient.train

        class Recording(fdata.ImageCache):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                caches.append(self)

        def recording(client, model, cache, *a, **k):
            # Every image a client's local training reads goes through this proxy.
            proxy = type("Proxy", (), {"batch": staticmethod(
                lambda idx, device: (seen.update(idx.tolist()), cache.batch(idx, device))[1])})()
            return original(client, model, proxy, *a, **k)

        # CCST: randomly initialised AdaIN networks (the released weights are not needed for the tests)
        weights = root / "adain.pth"
        weights.touch()
        with patch("algorithms.server.fedavg.FedORCANet", TinyNet), \
                patch("algorithms.server.fedorca.PretrainedTeacher", TinyTeacher), \
                patch("algorithms.server.ccst.load_adain", _random_adain), \
                patch("algorithms.data.ImageCache", Recording), patch.object(FedAvgClient, "train", recording), \
                redirect_stdout(io.StringIO()):
            rows = main(["--method", method, "--data-root", str(root / "data"), "--output-dir", str(root / method),
                         "--ccst-vgg-path", str(weights), "--ccst-decoder-path", str(weights),
                         "--target-domain", "photo", "--rounds", "2", "--local-epochs", "1", "--seeds", "1", "2",
                         "--image-size", "16", "--batch-size", "16", "--workers", "0",
                         "--no-pretrained", "--device", "cpu", *extra])
        return rows, seen, caches[0]

    def test_methods_run_and_training_never_touches_target(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "data")
            for method in SERVERS:
                # Tiny models keep the view loss high; a wide band makes the H2 controller engage.
                extra = ["--hardness-band", "10", "0.05"] if method == "fedorca" else []
                rows, seen, cache = self.run_cli(root, method, extra)
                self.assertEqual(len(rows), 2)
                samples, _ = discover(root / "data", "pacs")
                test = set(cache.indices(samples["photo"]).tolist())
                self.assertTrue(seen and not seen & test, method)
                metrics = list(csv.DictReader((root / method / "seed1/photo/metrics.csv").open()))
                self.assertEqual(len(metrics), 2)
                self.assertEqual(float(metrics[-1]["ce_view"]) > 0,
                                 method in ("fedorca", "fedalign", "fedspa", "ccst"), method)
                for key, owner in (("l2r", "fedsr"), ("cmi", "fedsr"), ("penalty", "fediir")):
                    self.assertEqual(float(metrics[-1][key]) > 0, method == owner, (method, key))
                self.assertEqual(float(metrics[-1]["hardness"]) > 0, method == "fedorca")
                table = list(csv.DictReader((root / method / "summary_mean.csv").open()))
                self.assertEqual([r["target"] for r in table], ["photo", "average"])
                log = (root / method / "launcher.log").read_text()
                self.assertEqual("H1 geometric" in log, method == "fedorca")
                self.assertIn(f"{METHOD_NAMES[method].upper()} HYPERPARAMETERS", log)
                self.assertEqual("FEDORCA HYPERPARAMETERS" in log, method == "fedorca")
                for text in ("EXPERIMENTAL SETUP", "CLIENT PARTITION",
                             "round  2/2", "test_accuracy=", "FINAL RESULT", f"method={method}"):
                    self.assertIn(text, log)
                self.assertEqual(log.count("] round "), 2 * 2)  # 2 seeds x 2 rounds, one line each
                self.assertEqual(log.count("FINAL (round 2) test_accuracy="), 2)  # one per fold
                config = json.loads((root / method / "config.json").read_text())
                self.assertEqual(config["clients_per_domain"], 2)
                self.assertEqual(json.loads((root / method / "seed1/photo/splits.json").read_text())["test"], 84)
                saved = torch.load(root / method / "seed1/photo/last.pt", weights_only=False)
                self.assertEqual(set(saved), {"model", "result", "config"})

    def test_presets_are_the_paper_configuration_and_baselines_run_alone(self):
        parser = build_parser()
        self.assertEqual(set(SERVERS), set(PRESETS))
        self.assertTrue(all(issubclass(server.client_class, FedAvgClient) for server in SERVERS.values()))
        args = resolve(parser.parse_args([]), parser)
        self.assertEqual((args.method, args.trifactor, args.iia_cue, args.pretrained_kd, args.kd_weight, args.kd_temperature,
                          args.kd_autoscale, args.view_consistency, args.view_consistency_mode, args.batch_size),
                         ("fedorca", True, True, "logits", 1.0, 2.0, 1.0, 2.0, "one-way", 64))
        for method in set(SERVERS) - {"fedorca"}:
            args = resolve(parser.parse_args(["--method", method]), parser)
            self.assertEqual((args.trifactor, args.iia_cue, args.pretrained_kd, args.view_consistency),
                             (False, False, "off", 0.0), method)
            for module in (["--trifactor"], ["--pretrained-kd", "logits"], ["--view-consistency", "1"], ["--iia-cue"]):
                with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                    resolve(parser.parse_args(["--method", method, *module]), parser)
        # Ablations: a part of the preset lapses with its module, but asking for it explicitly is an error.
        args = resolve(parser.parse_args(["--no-trifactor"]), parser)
        self.assertEqual((args.iia_cue, args.view_consistency, args.pretrained_kd), (False, 0.0, "logits"))
        args = resolve(parser.parse_args(["--pretrained-kd", "off"]), parser)
        self.assertEqual(args.view_consistency, 2.0)
        for bad in (["--no-trifactor", "--iia-cue"], ["--no-trifactor", "--view-consistency", "2"]):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                resolve(parser.parse_args(bad), parser)

    def test_pretrained_kd_runs_and_is_on_by_default(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "data")
            rows, seen, cache = self.run_cli(root, "fedorca", ["--kd-weight", "0.5"])
            self.assertEqual(len(rows), 2)
            samples, _ = discover(root / "data", "pacs")
            self.assertFalse(seen & set(cache.indices(samples["photo"]).tolist()))
            with (root / "fedorca/seed1/photo/metrics.csv").open() as handle:
                metrics = list(csv.DictReader(handle))
            self.assertGreater(float(metrics[-1]["kd"]), 0)
            log = (root / "fedorca/launcher.log").read_text()
            self.assertIn("PKC                : logits | weight=0.5", log)
            self.assertIn(" kd=", log)
        parser = build_parser()
        self.assertEqual(resolve(parser.parse_args([]), parser).pretrained_kd, "logits")
        self.assertEqual(resolve(parser.parse_args(["--method", "fedavg"]), parser).pretrained_kd, "off")
        for bad in (["--kd-weight", "-1"], ["--kd-temperature", "0"], ["--method", "fedavg", "--pretrained-kd", "logits"]):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                resolve(parser.parse_args(bad), parser)

    def test_fedspa_runs_never_sees_the_target_and_uses_paper_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "data")
            rows, seen, cache = self.run_cli(root, "fedspa")
            self.assertEqual(len(rows), 2)
            samples, _ = discover(root / "data", "pacs")
            self.assertFalse(seen & set(cache.indices(samples["photo"]).tolist()))
            with (root / "fedspa/seed1/photo/metrics.csv").open() as handle:
                metrics = list(csv.DictReader(handle))
            self.assertGreater(float(metrics[-1]["mse"]), 0)
            self.assertGreater(int(metrics[-1]["descriptor_upload_bytes"]), 0)
            log = (root / "fedspa/launcher.log").read_text()
            self.assertIn("FEDSPA HYPERPARAMETERS", log)
            self.assertIn("(MSE, SupCon, JS) = [1.0, 1.5, 1.5]", log)  # paper Table 1, PACS
            self.assertNotIn("FEDORCA HYPERPARAMETERS", log)
            saved = torch.load(root / "fedspa/seed1/photo/last.pt", weights_only=False)
            self.assertTrue(any(k.startswith("agcf_spa.") for k in saved["model"]))  # AGCF is aggregated
        parser = build_parser()
        args = resolve(parser.parse_args(["--method", "fedspa"]), parser)
        self.assertEqual((args.batch_size, args.fedspa_lambdas), (64, [1.0, 1.5, 1.5]))
        args = resolve(parser.parse_args(["--method", "fedspa", "--dataset", "officehome", "--check-data"]), parser)
        self.assertEqual(args.fedspa_lambdas, [2.0, 0.5, 1.0])
        self.assertEqual(resolve(parser.parse_args([]), parser).batch_size, 64)
        for bad in (["--method", "fedspa", "--pretrained-kd", "logits"], ["--method", "fedspa", "--trifactor"]):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                resolve(parser.parse_args(bad), parser)

    def test_view_consistency_runs_logs_and_is_on_by_default(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "data")
            rows, seen, cache = self.run_cli(root, "fedorca", ["--view-consistency", "2"])
            self.assertEqual(len(rows), 2)
            samples, _ = discover(root / "data", "pacs")
            self.assertFalse(seen & set(cache.indices(samples["photo"]).tolist()))
            with (root / "fedorca/seed1/photo/metrics.csv").open() as handle:
                metrics = list(csv.DictReader(handle))
            self.assertGreater(float(metrics[-1]["mse"]), 0)
            log = (root / "fedorca/launcher.log").read_text()
            self.assertIn("AVC                : weight=2.0 | MSE(f_view, sg(f_clean))", log)
            self.assertIn(" view_mse=", log)
        parser = build_parser()
        self.assertEqual(resolve(parser.parse_args([]), parser).view_consistency, 2.0)
        self.assertEqual(resolve(parser.parse_args(["--view-consistency", "0"]), parser).view_consistency, 0.0)
        for bad in (["--view-consistency", "-1"], ["--view-consistency", "1", "--no-trifactor"]):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                resolve(parser.parse_args(bad), parser)

    def test_cue_family_runs_and_is_on_by_default(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "data")
            rows, seen, cache = self.run_cli(root, "fedorca", ["--iia-cue"])
            self.assertEqual(len(rows), 2)
            samples, _ = discover(root / "data", "pacs")
            self.assertFalse(seen & set(cache.indices(samples["photo"]).tolist()))
            self.assertIn("content-cue removal", (root / "fedorca/launcher.log").read_text())
        parser = build_parser()
        self.assertTrue(resolve(parser.parse_args([]), parser).iia_cue)
        self.assertFalse(resolve(parser.parse_args(["--no-iia-cue"]), parser).iia_cue)
        self.assertFalse(resolve(parser.parse_args(["--no-trifactor"]), parser).iia_cue)  # lapses with IIA
        with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            resolve(parser.parse_args(["--iia-cue", "--no-trifactor"]), parser)

    def test_view_consistency_modes_change_only_the_gradient_path(self):
        torch.manual_seed(0)
        clean = torch.randn(4, 8, requires_grad=True)
        view = torch.randn(4, 8, requires_grad=True)
        for mode, (grad_clean, grad_view) in (("one-way", (False, True)), ("symmetric", (True, True)),
                                              ("reverse", (True, False))):
            clean.grad = view.grad = None
            if mode == "symmetric":
                loss = F.mse_loss(view, clean)
            elif mode == "reverse":
                loss = F.mse_loss(view.detach(), clean)
            else:
                loss = F.mse_loss(view, clean.detach())
            loss.backward()
            self.assertEqual((clean.grad is not None, view.grad is not None), (grad_clean, grad_view))
        for mode in ("symmetric", "reverse"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                fixture(root / "data")
                rows, _, _ = self.run_cli(root, "fedorca", ["--view-consistency", "2", "--view-consistency-mode", mode])
                self.assertEqual(len(rows), 2)
        parser = build_parser()
        self.assertEqual(resolve(parser.parse_args([]), parser).view_consistency_mode, "one-way")
        with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            resolve(parser.parse_args(["--view-consistency", "0", "--view-consistency-mode", "symmetric"]), parser)

    def test_augmix_gpu_port_matches_the_official_operations(self):
        from PIL import Image
        from third_party import augmix_gpu, augmix_official
        rng = np.random.default_rng(0)
        images = rng.integers(0, 256, (6, 24, 24, 3)).astype(np.uint8)
        images[0, :, :, 1] = 7  # a constant channel (autocontrast / equalize leave it unchanged)
        images[1] = (images[1] // 64) * 64  # few grey levels
        batch = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
        to_np = lambda t: t.permute(0, 2, 3, 1).numpy()
        pil = [Image.fromarray(im) for im in images]
        from PIL import ImageOps
        self.assertTrue(np.array_equal(to_np(augmix_gpu.autocontrast(batch)),
                                       np.stack([np.asarray(ImageOps.autocontrast(im)) for im in pil])))
        self.assertTrue(np.array_equal(to_np(augmix_gpu.equalize(batch)),
                                       np.stack([np.asarray(ImageOps.equalize(im)) for im in pil])))
        for bits in (1, 3, 4):
            self.assertTrue(np.array_equal(to_np(augmix_gpu.posterize(batch, torch.full((6,), bits))),
                                           np.stack([np.asarray(ImageOps.posterize(im, bits)) for im in pil])))
        for threshold in (231, 254, 128):
            self.assertTrue(np.array_equal(to_np(augmix_gpu.solarize(batch, torch.full((6,), threshold))),
                                           np.stack([np.asarray(ImageOps.solarize(im, threshold)) for im in pil])))
        augmix_official.IMAGE_SIZE = 24
        ones, zeros = torch.ones(6, dtype=torch.float64), torch.zeros(6, dtype=torch.float64)
        for shift in (3, -5, 7):
            for axis, matrix in (("x", (1, 0, shift, 0, 1, 0)), ("y", (1, 0, 0, 0, 1, shift))):
                expected = np.stack([np.asarray(im.transform((24, 24), Image.AFFINE, matrix, resample=Image.BILINEAR))
                                     for im in pil])
                got = augmix_gpu.affine(batch, torch.tensor(matrix, dtype=torch.float64).expand(6, 6))
                self.assertTrue(np.array_equal(to_np(got), expected), (axis, shift))
        # Rotation and shear: Pillow's bilinear affine (border rule, truncation) reproduced per pixel.
        for degrees in (1, -2, 7):
            expected = np.stack([np.asarray(im.rotate(degrees, resample=Image.BILINEAR)) for im in pil])
            got = to_np(augmix_gpu.affine(batch, augmix_gpu.rotate_matrix(torch.full((6,), float(degrees),
                                                                                    dtype=torch.float64), 24, 24)))
            self.assertTrue(np.array_equal(got, expected), degrees)
        for shear in (0.03, -0.02, 0.3):
            for matrix in ((1, shear, 0, 0, 1, 0), (1, 0, 0, shear, 1, 0)):
                expected = np.stack([np.asarray(im.transform((24, 24), Image.AFFINE, matrix, resample=Image.BILINEAR))
                                     for im in pil])
                got = to_np(augmix_gpu.affine(batch, torch.tensor(matrix, dtype=torch.float64).expand(6, 6)))
                self.assertTrue(np.array_equal(got, expected), matrix)
        # Parameters at severity 1 (augmentations.py): posterize keeps 4 bits, rotation <= 2 degrees, shift <= 7 px.
        level = augmix_gpu.sample_level(10000, 1, torch.Generator().manual_seed(0), "cpu")
        self.assertEqual(set((4 - augmix_gpu.int_parameter(level, 4)).long().tolist()), {4})
        self.assertLessEqual(int(augmix_gpu.int_parameter(level, 30).max()), 2)
        self.assertLessEqual(int(augmix_gpu.int_parameter(level, 224 / 3).max()), 7)
        # The full AugMix image: deterministic for a seeded generator, in [0, 1], convex mixture of uint8 chains.
        from third_party.augmix_gpu import augmix_views
        x = batch.float() / 255
        a1, a2 = augmix_views(x, 2, torch.Generator().manual_seed(1))
        b1, b2 = augmix_views(x, 2, torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(a1, b1) and torch.equal(a2, b2))
        self.assertEqual(a1.shape, x.shape)
        self.assertFalse(torch.allclose(a1, a2))
        self.assertTrue(bool((a1 >= 0).all() and (a1 <= 1).all()))


    def test_resnet_flags_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "data")
            rows, seen, cache = self.run_cli(root, "fedorca", ["--backbone", "resnet18", "--optimizer", "sgd"])
            self.assertEqual(len(rows), 2)
            samples, _ = discover(root / "data", "pacs")
            self.assertFalse(seen & set(cache.indices(samples["photo"]).tolist()))
            log = (root / "fedorca/launcher.log").read_text()
            self.assertIn("ResNet-18", log)
            self.assertIn("SGD momentum=0.9", log)


    def test_ablations_run(self):
        # Ablation rows (Table 4): + IIA without cue, + cue (CE only), + AVC; IIA + PKC without AVC; PKC alone
        for flags in (["--no-iia-cue", "--view-consistency", "0", "--pretrained-kd", "off"],
                      ["--view-consistency", "0", "--pretrained-kd", "off"], ["--pretrained-kd", "off"],
                      ["--view-consistency", "0"], ["--no-trifactor"]):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                fixture(root / "data")
                rows, _, _ = self.run_cli(root, "fedorca", flags)
                self.assertEqual(len(rows), 2)

    def test_preset_overrides_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "data")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--data-root", str(root / "data"), "--check-data"]), [])
            with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                main(["--data-root", str(root / "data"), "--check-data", "--hardness-band", "0.05", "0.7"])
            # CCST refuses to start without the AdaIN weights
            with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                main(["--method", "ccst", "--data-root", str(root / "data"), "--check-data",
                      "--ccst-vgg-path", str(root / "missing.pth")])


if __name__ == "__main__":
    unittest.main()
