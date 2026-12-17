import torch

from ..client.fedorca import FedORCAClient
from ..model import PretrainedTeacher
from .fedavg import FedAvgServer


class FedORCAServer(FedAvgServer):
    client_class = FedORCAClient

    def setup(self):
        args = self.args
        # PKC teacher: the frozen ImageNet model of the student's architecture (training only)
        self.teacher = PretrainedTeacher(args.pretrained, args.backbone).to(self.device) \
            if args.pretrained_kd != "off" else None
        self.spectra = None

    def make_client(self, index, data):
        return self.client_class(self.args, index, data, self.model, self.cache, self.device, teacher=self.teacher)

    def before_round(self, round_index, global_state):
        # IIA: the clients' mean amplitude spectra, collected once
        if round_index == 0:
            self.spectra = torch.stack([c.spectrum for c in self.clients]) if self.args.trifactor else None
        return dict(spectrum_upload_bytes=sum(s.numel() * 4 for s in self.spectra)
                    if self.spectra is not None and round_index == 0 else 0)

    # Each client receives the other clients' spectra
    def client_context(self, k):
        others = [j for j in range(len(self.clients)) if j != k]
        return dict(foreign_spectra=self.spectra[others] if self.spectra is not None else None)

    def log_terms(self, row):
        args = self.args
        return ((f"ce_view={row['ce_view']:.4f} " if args.trifactor else "")
                + (f"kd={row['kd']:.4f} " if args.pretrained_kd != "off" else "")
                + (f"view_mse={row['mse']:.4f} " if args.view_consistency > 0 else "")
                + (f"hardness={row['hardness']:.2f} " if args.trifactor and args.hardness == "adaptive" else ""))
