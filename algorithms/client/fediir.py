# Ported from the FedAlign code base (github.com/sunnyinAI/FedALign, algorithm/client/fediir.py)

import torch
from torch import autograd
from torch.nn import functional as F

from ..data import random_batches
from .fedavg import FedAvgClient


class FedIIRClient(FedAvgClient):
    min_batch = 2

    # Official get_client_grad: CE gradient w.r.t. the classifier, averaged over the client's shuffled batches
    def classifier_grad(self, model, cache, generator):
        params = list(model.classifier.parameters())
        grad_sum = tuple(torch.zeros_like(p) for p in params)
        batches = random_batches(self.size, self.args.batch_size, generator)
        for local in batches:
            logits, _ = model(cache.batch(self.indices[local], self.device))
            loss = F.cross_entropy(logits, self.labels_device[local.to(self.device)])
            grad_batch = autograd.grad(loss, params, create_graph=False)
            grad_sum = tuple(g1 + g2 for g1, g2 in zip(grad_sum, grad_batch))
        return tuple(grad / len(batches) for grad in grad_sum)

    # CE + gamma * squared distance of the batch's classifier gradient to the server's mean gradient
    def loss(self, model, x, y, grad_mean=None, **context):
        logits, _ = model(x)
        loss_erm = F.cross_entropy(logits, y)
        grad_client = autograd.grad(loss_erm, model.classifier.parameters(), create_graph=True)
        penalty_value = 0
        for g_client, g_mean in zip(grad_client, grad_mean):
            penalty_value += torch.sum((g_client - g_mean) ** 2)
        loss = loss_erm + self.args.fediir_gamma * penalty_value
        return loss, dict(ce=loss_erm.detach(), penalty=penalty_value.detach())
