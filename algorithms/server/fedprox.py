from ..client.fedprox import FedProxClient
from .fedavg import FedAvgServer


class FedProxServer(FedAvgServer):
    client_class = FedProxClient
