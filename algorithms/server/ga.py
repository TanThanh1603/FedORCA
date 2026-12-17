# Ported from the FedAlign code base (github.com/sunnyinAI/FedALign, algorithm/server/GA.py)

from copy import deepcopy

from ..client.ga import GAClient
from .fedavg import FedAvgServer, accumulate


# Official get_agg_weight: in round 1 by client batch counts, then each weight moves by step * centred gap / max
# centred gap from the previous round's weight, renormalised
def ga_weights(gaps, previous, batches, step_size):
    if not gaps:
        return [n / sum(batches) for n in batches]
    mean_gap = sum(gaps) / len(gaps)
    centred = [gap - mean_gap for gap in gaps]
    max_centred = max(centred)
    prime = [step_size * gap / max_centred + previous[i] for i, gap in enumerate(centred)]
    return [weight / sum(prime) for weight in prime]


class GAServer(FedAvgServer):
    client_class = GAClient

    def setup(self):
        self.gaps, self.weights, self.local_states = [], None, []

    def before_round(self, round_index, global_state):
        # Step size decays linearly over the rounds
        self.step_size = self.args.ga_step_size * (self.args.rounds - round_index) / self.args.rounds / 3
        return {}

    def after_client(self, k):
        self.local_states.append(deepcopy(self.model.state_dict()))

    def aggregate(self, global_state, aggregate):
        self.weights = ga_weights(self.gaps, self.weights, [c.batches for c in self.clients], self.step_size)
        total = {}
        for state, weight in zip(self.local_states, self.weights):
            accumulate(total, state, weight)
        self.local_states = []
        return total

    def after_aggregate(self):
        self.gaps = [c.generalization_gap(self.global_model, self.cache, self.generator) for c in self.clients]

    def log_terms(self, row):
        return "weights=[" + " ".join(f"{w:.3f}" for w in self.weights) + "] "
