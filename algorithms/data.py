import fcntl
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DATASETS = {
    "pacs": ("photo", "art_painting", "cartoon", "sketch"),
    "officehome": ("Art", "Clipart", "Product", "Real_World"),
    "minidomainnet": ("clipart", "painting", "real", "sketch"),
}
# Per-dataset image size overrides (default 224 for every dataset)
IMAGE_SIZE = {}
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache"


# OfficeHome ships "Real World" with a space, named Real_World here
def _domain_folder(root, domain):
    for name in (domain, domain.replace("_", " ")):
        if (root / name).is_dir():
            return root / name
    raise ValueError(f"Missing domain folder: {root / domain}")


# MiniDomainNet split lists; train and test lists of a domain are merged, as in the official FedAlign code
def _discover_split_lists(root, domains):
    names, samples = {}, {}
    for domain in domains:
        items = []
        for part in ("train", "test"):
            listing = root / "splits_mini" / f"{domain}_{part}.txt"
            if not listing.is_file():
                raise ValueError(f"Missing split list: {listing}")
            for line in listing.read_text().splitlines():
                if not line.strip():
                    continue
                relative, label = line.rsplit(" ", 1)
                label, name = int(label), relative.split("/")[1]
                if names.setdefault(label, name) != name:
                    raise ValueError(f"label {label} is both {names[label]} and {name}")
                items.append((str(root / "raw" / relative), label))
        if not items:
            raise ValueError(f"{domain}: no images")
        samples[domain] = items
    if sorted(names) != list(range(len(names))):
        raise ValueError("labels must be 0 .. C-1")
    missing = [path for items in samples.values() for path, _ in items if not Path(path).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} listed images are missing, e.g. {missing[0]}")
    return samples, {names[label]: label for label in sorted(names)}


# {domain: [(path, label)]} and the class map
def discover(root, dataset):
    root = Path(root).expanduser().resolve()
    domains = DATASETS[dataset]
    if dataset == "minidomainnet":
        return _discover_split_lists(root, domains)
    classes = None
    folders = {domain: _domain_folder(root, domain) for domain in domains}
    for domain in domains:
        folder = folders[domain]
        found = sorted(p.name for p in folder.iterdir() if p.is_dir())
        if classes is None:
            classes = found
        elif found != classes:
            raise ValueError(f"{domain}: class folders differ from {domains[0]}")
    mapping = {name: index for index, name in enumerate(classes)}
    samples = {}
    for domain in domains:
        items = [(str(path), mapping[name]) for name in classes
                 for path in sorted((folders[domain] / name).iterdir())
                 if path.suffix.lower() in IMAGE_EXTENSIONS]
        if not items:
            raise ValueError(f"{domain}: no images")
        samples[domain] = items
    return samples, mapping


LABEL_MIN_IMAGES = 10  # minimum images per client in the label-Dirichlet split


# Split one domain's training images over its clients with per-class proportions ~ Dir(alpha)
def _label_dirichlet(indices, labels, clients, alpha, rng):
    labels = np.asarray(labels)
    for _ in range(1000):
        parts = [[] for _ in range(clients)]
        for label in np.unique(labels):
            members = indices[labels == label]
            cuts = (np.cumsum(rng.dirichlet(np.full(clients, alpha)))[:-1] * len(members)).astype(int)
            for part, chunk in zip(parts, np.split(members, cuts)):
                part.extend(chunk.tolist())
        if min(map(len, parts)) >= LABEL_MIN_IMAGES:
            return [np.array(part, dtype=int) for part in parts]
    raise ValueError(f"No label-Dirichlet split with >= {LABEL_MIN_IMAGES} images per client")


# Leave-one-domain-out split: each source domain goes to its own clients (90%) and the pooled validation set (10%);
# the target domain is the test set
def partition(samples, target, clients_per_domain=2, val_fraction=0.1, seed=42, label_alpha=None):
    if target not in samples:
        raise ValueError(f"Unknown target domain {target}")
    rng = np.random.RandomState(seed)
    label_rng = np.random.RandomState(seed + 1)  # separate stream keeps the shuffles of the even split
    clients, validation = [], []
    for domain, items in samples.items():
        if domain == target:
            continue
        order = rng.permutation(len(items))
        cut = int(len(items) * (1 - val_fraction))
        validation += [items[i] for i in order[cut:]]
        train = order[:cut]
        parts = (np.array_split(train, clients_per_domain) if label_alpha is None else
                 _label_dirichlet(train, [items[i][1] for i in train], clients_per_domain, label_alpha, label_rng))
        for part in parts:
            clients.append(dict(domain=domain, items=[items[i] for i in part]))
    test = list(samples[target])
    # No image may appear in two splits
    seen = set()
    for split in [c["items"] for c in clients] + [validation, test]:
        for path, _ in split:
            if path in seen:
                raise ValueError(f"Split leakage: {path}")
            seen.add(path)
    return clients, validation, test


class _Decode(Dataset):
    def __init__(self, paths, size):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # Resize((size, size)) without crop, as in FedAlign
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        return torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1)


# All images decoded once to uint8 [N, 3, S, S]; caches above RAM_LIMIT are a memory-mapped file in CACHE_DIR
# On-disk cache of the given images at `size` px, keyed by their paths
def cache_file(paths, size, folder):
    key = hashlib.sha256(("\n".join(paths) + f"\n{size}").encode()).hexdigest()[:16]
    return Path(folder) / f"images_{size}px_{len(paths)}_{key}.u8"


class ImageCache:

    PIN_LIMIT = 4 << 30
    RAM_LIMIT = 8 << 30

    def __init__(self, paths, size, workers=6, cache_dir=None):
        paths = list(paths)
        self.index = {path: i for i, path in enumerate(paths)}
        shape = (len(paths), 3, size, size)
        nbytes = int(np.prod(shape))
        if nbytes <= self.RAM_LIMIT:
            pin = torch.cuda.is_available() and nbytes <= self.PIN_LIMIT
            self.images = torch.empty(shape, dtype=torch.uint8, pin_memory=pin)
            self._fill(self.images, paths, size, workers)
        else:
            self.images = self._on_disk(paths, size, workers, Path(cache_dir or CACHE_DIR), shape)

    @staticmethod
    def _fill(target, paths, size, workers):
        loader = DataLoader(_Decode(paths, size), batch_size=64, num_workers=workers)
        start = 0
        for batch in loader:
            target[start:start + len(batch)] = batch
            start += len(batch)

    def _on_disk(self, paths, size, workers, folder, shape):
        folder.mkdir(parents=True, exist_ok=True)
        path = cache_file(paths, size, folder)
        done = path.with_name(path.name + ".done")
        with open(path.with_name(path.name + ".lock"), "w") as lock:
            # One writer; later runs wait, then reuse the finished file
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not done.exists():
                partial = path.with_name(path.name + ".partial")
                array = np.memmap(partial, dtype=np.uint8, mode="w+", shape=shape)
                self._fill(torch.from_numpy(array), paths, size, workers)
                array.flush()
                del array
                os.replace(partial, path)
                done.write_text(f"{len(paths)} images, {size} px\n")
        return torch.from_numpy(np.memmap(path, dtype=np.uint8, mode="c", shape=shape))

    def indices(self, items):
        return torch.tensor([self.index[path] for path, _ in items], dtype=torch.long)

    def batch(self, indices, device):
        return self.images[indices].to(device, non_blocking=True).float().div_(255)


# Shuffled minibatches covering every sample once
def random_batches(n, batch_size, generator):
    order = torch.randperm(n, generator=generator)
    return [order[i:i + batch_size] for i in range(0, n, batch_size)]
