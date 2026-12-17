# Server side of FedAlign, ported from the FedAlign code base (github.com/sunnyinAI/FedALign, algorithm/server/fedalign.py)

from ..client.fedalign import FedAlignClient
from .fedavg import FedAvgServer

UPLOAD_RATIO = 0.1  # --r of the official server


class FedAlignServer(FedAvgServer):
    client_class = FedAlignClient

    def before_round(self, round_index, global_state):
        # Statistic pool upload (unused by the released MixStyle): channel mean and std of int(r * n) images
        return dict(descriptor_upload_bytes=sum(int(c.size * UPLOAD_RATIO) * 6 * 4 for c in self.clients))

    def log_terms(self, row):
        return (f"ce_view={row['ce_view']:.4f} mse={row['mse']:.4f} supcon={row['supcon']:.4f} "
                f"js={row['consistency']:.4f} ")
