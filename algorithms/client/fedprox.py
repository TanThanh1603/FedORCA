# Ported from the FedAlign code base (github.com/sunnyinAI/FedALign, algorithm/client/fedprox.py)

from .fedavg import FedAvgClient


class FedProxClient(FedAvgClient):
    min_batch = 2

    def train(self, model, cache, generators, **context):
        # Proximal anchor: the global weights the round starts from
        self.anchor = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        try:
            return super().train(model, cache, generators, **context)
        finally:
            self.anchor = None

    # Gradient of the proximal term mu / 2 * ||w - w_global||^2, added after backward as in the official loop
    def before_step(self, model):
        for w, w_t in zip([p for p in model.parameters() if p.requires_grad], self.anchor):
            w.grad.data += self.args.fedprox_mu * (w.data - w_t.data)
