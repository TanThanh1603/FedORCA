from ..client.fedsr import FedSRClient, FedSRNet
from .fedavg import FedAvgServer


class FedSRServer(FedAvgServer):
    client_class = FedSRClient

    def build_model(self):
        return FedSRNet(super().build_model())

    def log_terms(self, row):
        return f"l2r={row['l2r']:.4f} cmi={row['cmi']:.4f} "
