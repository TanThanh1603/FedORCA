# Ported from the FedAlign code base (github.com/sunnyinAI/FedALign, algorithm/client/fedsr.py and Model_4_FedSR
# in model/models.py)

import torch
from torch import distributions, nn
from torch.nn import functional as F

from ..model import normalize_imagenet
from .fedavg import FedAvgClient


# Probabilistic representation z ~ N(mu(x), softplus(sigma(x))): a linear layer of size 2 * d on the backbone's d-d
# output (Model_4_FedSR replaces the backbone's last layer by it), the classifier on z, and the class-conditional
# reference r(z | y) = N(r_mu[y], softplus(r_sigma[y])) with the scale C
class FedSRNet(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.z_dim = net.classifier.in_features
        num_classes = net.classifier.out_features
        self.dist = nn.Linear(self.z_dim, 2 * self.z_dim)
        self.r_mu = nn.Parameter(torch.zeros(num_classes, self.z_dim))
        self.r_sigma = nn.Parameter(torch.ones(num_classes, self.z_dim))
        self.C = nn.Parameter(torch.ones([]))

    def featurize(self, x, num_samples=1, return_dist=False):
        z_params = self.dist(self.net.base(normalize_imagenet(x)))
        z_mu = z_params[:, :self.z_dim]
        z_sigma = F.softplus(z_params[:, self.z_dim:])
        z_dist = distributions.Independent(distributions.normal.Normal(z_mu, z_sigma), 1)
        z = z_dist.rsample([num_samples]).view([-1, self.z_dim])
        if return_dist:
            return z, (z_mu, z_sigma)
        return z

    # One sample of z, also at test time (official forward)
    def forward(self, x):
        z = self.featurize(x)
        return self.net.classifier(z), z


class FedSRClient(FedAvgClient):
    min_batch = 2

    def loss(self, model, x, y, **context):
        l2r_coeff, cmi_coeff = self.args.fedsr_l2r, self.args.fedsr_cmi
        z, (z_mu, z_sigma) = model.featurize(x, return_dist=True)
        output = model.net.classifier(z)
        ce = F.cross_entropy(output, y)
        obj = ce
        reg_l2r = torch.zeros_like(obj)
        reg_cmi = torch.zeros_like(obj)
        if l2r_coeff != 0.0:
            reg_l2r = z.norm(dim=1).mean()
            obj = obj + l2r_coeff * reg_l2r
        if cmi_coeff != 0.0:
            # KL(N(C z_mu, C z_sigma) || r(z | y))
            r_sigma_softplus = F.softplus(model.r_sigma)
            r_mu = model.r_mu[y]
            r_sigma = r_sigma_softplus[y]
            z_mu_scaled = z_mu * model.C
            z_sigma_scaled = z_sigma * model.C
            reg_cmi = (torch.log(r_sigma) - torch.log(z_sigma_scaled)
                       + (z_sigma_scaled ** 2 + (z_mu_scaled - r_mu) ** 2) / (2 * r_sigma ** 2) - 0.5)
            reg_cmi = reg_cmi.sum(1).mean()
            obj = obj + cmi_coeff * reg_cmi
        return obj, dict(ce=ce.detach(), l2r=reg_l2r.detach(), cmi=reg_cmi.detach())
