import csv
import json
import logging
import random
import time
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from ..client.fedavg import LOSSES, FedAvgClient
from ..data import partition
from ..model import FedORCANet

log = logging.getLogger("fedorca")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate(model, cache, indices, labels, device, batch_size=128):
    model.eval()
    correct, total_loss = 0, 0.0
    for i in range(0, len(indices), batch_size):
        y = labels[i:i + batch_size].to(device)
        logits, _ = model(cache.batch(indices[i:i + batch_size], device))
        total_loss += float(F.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(1) == y).sum())
    return dict(accuracy=100 * correct / len(indices), loss=total_loss / len(indices))


@torch.no_grad()
def accumulate(total, state, weight):
    for name, tensor in state.items():
        value = tensor.detach()
        if name not in total:
            total[name] = value * weight if value.is_floating_point() else value.clone()
        elif value.is_floating_point():
            total[name].add_(value, alpha=weight)
        else:
            total[name] = torch.maximum(total[name], value)


def state_bytes(state):
    return sum(t.numel() * t.element_size() for t in state.values())


class FedAvgServer:
    client_class = FedAvgClient

    def __init__(self, args, samples, cache, target, output_dir, seed, device):
        self.args, self.samples, self.cache, self.target = args, samples, cache, target
        self.output_dir, self.seed, self.device = output_dir, seed, device

    # ----------------------------------------------------------------------------------------------- method hooks
    def build_model(self):
        return FedORCANet(self.args.num_classes, self.args.pretrained, backbone=self.args.backbone)

    def make_client(self, index, data):
        return self.client_class(self.args, index, data, self.model, self.cache, self.device)

    def setup(self):
        pass

    # Server-side work before local training; returns extra per-round metrics
    def before_round(self, round_index, global_state):
        return {}

    def client_context(self, k):
        return {}

    def before_client(self, k):
        pass

    def after_client(self, k):
        pass

    # `aggregate` is the size-weighted FedAvg state; a method may replace it
    def aggregate(self, global_state, aggregate):
        return aggregate

    # FedAvg weight of client k: its train-image share
    def client_weight(self, k):
        return self.clients[k].size / self.total_size

    def after_aggregate(self):
        pass

    def log_terms(self, row):
        return ""

    def finish(self):
        pass

    # Final-round evaluation beyond the global model's own head (none for the baselines); may override result fields
    def final_evaluation(self, rows, val_idx, val_y, test_idx, test_y):
        return {}

    # ----------------------------------------------------------------------------------------------- one fold
    def run(self):
        args, cache, device, seed = self.args, self.cache, self.device, self.seed
        seed_everything(seed)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        parts, validation, test = partition(self.samples, self.target, args.clients_per_domain, args.val_fraction,
                                            args.split_seed, args.label_alpha)
        data = [dict(domain=p["domain"], indices=cache.indices(p["items"]),
                     labels=torch.tensor([label for _, label in p["items"]])) for p in parts]
        names = [f"{d['domain']}#{k}" for k, d in enumerate(data)]
        log.info(f"--- seed {seed} | target {self.target} | clients "
                 f"{[(name, len(d['indices'])) for name, d in zip(names, data)]} | val {len(validation)} | "
                 f"test {len(test)}")
        (self.output_dir / "splits.json").write_text(json.dumps(dict(
            target=self.target, clients=[dict(name=name, domain=d["domain"], size=len(d["indices"]))
                                         for name, d in zip(names, data)],
            validation=len(validation), test=len(test)), indent=2))
        val_idx, val_y = cache.indices(validation), torch.tensor([l for _, l in validation])
        test_idx, test_y = cache.indices(test), torch.tensor([l for _, l in test])
        self.evaluation = (val_idx, val_y, test_idx, test_y)
        self.validation = validation

        self.global_model = self.build_model().to(device)
        # All clients share one training model; each keeps its own optimizer
        self.model = deepcopy(self.global_model)
        # CPU generator for batching, device generator for augmentation
        self.generator = torch.Generator().manual_seed(seed)
        self.device_generator = torch.Generator(device=device).manual_seed(seed + 1)
        self.setup()
        self.clients = [self.make_client(k, d) for k, d in enumerate(data)]
        self.total_size = sum(c.size for c in self.clients)
        rows = []
        with (self.output_dir / "metrics.csv").open("w", newline="") as handle:
            writer = None
            for round_index in range(args.rounds):
                started = time.perf_counter()
                if torch.device(device).type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                global_state = deepcopy(self.global_model.state_dict())
                extra = dict(style_seconds=0.0, style_upload_bytes=0, spectrum_upload_bytes=0, descriptor_upload_bytes=0)
                extra.update(self.before_round(round_index, global_state))
                aggregate, losses = {}, []
                for k, client in enumerate(self.clients):
                    self.model.load_state_dict(global_state)
                    lr = client.lr
                    self.before_client(k)
                    stats = client.train(self.model, cache, (self.generator, self.device_generator),
                                         **self.client_context(k))
                    losses.append((client.size, stats))
                    self.after_client(k)
                    if getattr(args, "save_rounds", False) and (round_index == args.rounds - 1 or getattr(args, "save_uploads", False)):
                        torch.save(self.model.state_dict(), self.output_dir / f"client{k}_round{round_index + 1:02d}.pt")
                    accumulate(aggregate, self.model.state_dict(), self.client_weight(k))
                aggregate = self.aggregate(global_state, aggregate)
                self.global_model.load_state_dict(aggregate)
                self.after_aggregate()
                # Analysis only: the global model after every round
                if getattr(args, "save_rounds", False):
                    torch.save(self.global_model.state_dict(), self.output_dir / f"global_round{round_index + 1:02d}.pt")
                local_seconds = time.perf_counter() - started - extra["style_seconds"]
                val = evaluate(self.global_model, cache, val_idx, val_y, device)
                tst = evaluate(self.global_model, cache, test_idx, test_y, device)
                mean = lambda key: sum(n * s[key] for n, s in losses) / self.total_size  # noqa: E731
                row = dict(round=round_index + 1, lr=lr, **{key: mean(key) for key in LOSSES},
                           source_val_accuracy=val["accuracy"], source_val_loss=val["loss"],
                           test_accuracy=tst["accuracy"], test_loss=tst["loss"], local_seconds=local_seconds,
                           style_seconds=extra["style_seconds"],
                           **({"gpu_peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1),
                               "gpu_peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / 2 ** 20, 1)}
                              if torch.device(device).type == "cuda" else {}),
                           round_seconds=time.perf_counter() - started,
                           model_upload_bytes=len(self.clients) * state_bytes(aggregate),
                           style_upload_bytes=extra["style_upload_bytes"],
                           spectrum_upload_bytes=extra["spectrum_upload_bytes"],
                           descriptor_upload_bytes=extra["descriptor_upload_bytes"])
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                log.info(f"[seed {seed} | {self.target}] round {round_index + 1:2d}/{args.rounds} lr={lr:.2e} "
                         f"ce={row['ce']:.4f} " + self.log_terms(row) + f"| source_val={val['accuracy']:6.2f}% | "
                         f"test_accuracy={tst['accuracy']:6.2f}% | {row['round_seconds']:.0f}s")
        self.finish()
        best = max(rows, key=lambda r: (r["source_val_accuracy"], -r["source_val_loss"]))
        result = dict(seed=seed, target=self.target, rounds=len(rows),
                      final_test_accuracy=rows[-1]["test_accuracy"],
                      final_source_val_accuracy=rows[-1]["source_val_accuracy"],
                      best_source_val_round=best["round"], test_at_best_source_val=best["test_accuracy"],
                      clients=len(self.clients), train_images=self.total_size, validation_images=len(validation),
                      test_images=len(test))
        result.update(self.final_evaluation(rows, val_idx, val_y, test_idx, test_y))
        torch.save(dict(model=self.global_model.state_dict(), result=result, config=vars(args).copy()),
                   self.output_dir / "last.pt")
        (self.output_dir / "result.json").write_text(json.dumps(result, indent=2))
        log.info(f"--- seed {seed} | target {self.target} | FINAL (round {len(rows)}) test_accuracy="
                 f"{result['final_test_accuracy']:.2f}% | source_val={result['final_source_val_accuracy']:.2f}%")
        return result
