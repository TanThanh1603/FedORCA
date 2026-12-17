# Server side of CCST in the online form of the FedAlign code base (github.com/sunnyinAI/FedALign, algorithm/server/ccst.py)

import time

import torch

from third_party.adain import load_adain
from ..client.ccst import CCSTClient, client_styles
from ..data import random_batches
from .fedavg import FedAvgServer


class CCSTServer(FedAvgServer):
    client_class = CCSTClient

    def setup(self):
        vgg, decoder = load_adain(self.args.ccst_vgg_path, self.args.ccst_decoder_path)
        self.adain = (vgg.to(self.device), decoder.to(self.device))

    # Official compute_statistic: the client's shuffled batches up to the upload ratio
    def bank_batches(self, client):
        batches = random_batches(client.size, self.args.batch_size, self.generator)
        limit = len(batches) * self.args.ccst_upload_ratio
        if limit <= 1:
            raise RuntimeError(f"CCST: client {client.name} has too few batches for --ccst-upload-ratio")
        return (self.cache.batch(client.indices[b], self.device) for i, b in enumerate(batches) if i + 1 < limit)

    def before_round(self, round_index, global_state):
        started = time.perf_counter()
        self.banks = [client_styles(self.adain[0], self.bank_batches(c)) for c in self.clients]
        upload = sum(t.numel() * t.element_size() for bank in self.banks for pair in bank for t in pair)
        return dict(style_seconds=time.perf_counter() - started, style_upload_bytes=upload)

    # The other clients' banks, concatenated
    def client_context(self, k):
        others = [bank for j, bank in enumerate(self.banks) if j != k]
        single = tuple(torch.cat([bank[0][i] for bank in others]) for i in (0, 1))
        overall = tuple(torch.cat([bank[1][i] for bank in others]) for i in (0, 1))
        return dict(adain=self.adain, banks=(single, overall))

    def log_terms(self, row):
        return f"ce_view={row['ce_view']:.4f} "
