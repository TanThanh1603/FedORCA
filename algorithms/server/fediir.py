# Ported from the FedAlign code base (github.com/sunnyinAI/FedALign, algorithm/server/fediir.py)

from copy import deepcopy

import torch

from ..client.fediir import FedIIRClient
from .fedavg import FedAvgServer


class FedIIRServer(FedAvgServer):
    client_class = FedIIRClient

    def setup(self):
        self.grad_mean = tuple(torch.zeros_like(p) for p in self.global_model.classifier.parameters())

    def before_round(self, round_index, global_state):
        # Each client's classifier gradient at the global model, in training mode as in the official code; the BN
        # statistics this pass moves are kept for the client's local training
        grads, self.start_states = [], []
        for client in self.clients:
            self.model.load_state_dict(global_state)
            self.model.train()
            grads.append(client.classifier_grad(self.model, self.cache, self.generator))
            self.start_states.append(deepcopy(self.model.state_dict()))
        mean_client_grad = tuple(torch.mean(torch.stack(g), dim=0) for g in zip(*grads))
        ema = self.args.fediir_ema
        self.grad_mean = tuple(ema * mean + (1 - ema) * mean_client
                               for mean, mean_client in zip(self.grad_mean, mean_client_grad))
        upload = len(self.clients) * sum(g.numel() * g.element_size() for g in self.grad_mean)
        return dict(descriptor_upload_bytes=upload)

    def before_client(self, k):
        self.model.load_state_dict(self.start_states[k])

    def client_context(self, k):
        return dict(grad_mean=self.grad_mean)

    def log_terms(self, row):
        return f"penalty={row['penalty']:.4g} "
