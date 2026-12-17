import torch

from ..client.fedspa import FedSPAClient, attach_agcf
from .fedavg import FedAvgServer


class FedSPAServer(FedAvgServer):
    client_class = FedSPAClient

    def build_model(self):
        # AGCF modules are aggregated like every other parameter
        return attach_agcf(super().build_model())

    def setup(self):
        self.descriptor_generator = torch.Generator().manual_seed(self.seed + 7)

    def before_round(self, round_index, global_state):
        # Each client uploads the descriptors of a random share of its images
        self.pool = [c.descriptors(self.cache, self.descriptor_generator) for c in self.clients]
        return dict(descriptor_upload_bytes=sum(t.numel() * 4 for d in self.pool for t in d))

    def client_context(self, k):
        # Each client receives the other clients' descriptors
        others = [j for j in range(len(self.clients)) if j != k]
        return dict(descriptors=[torch.cat([self.pool[j][part] for j in others]) for part in range(3)])

    def log_terms(self, row):
        return (f"ce_view={row['ce_view']:.4f} mse={row['mse']:.4f} supcon={row['supcon']:.4f} "
                f"js={row['consistency']:.4f} ")
