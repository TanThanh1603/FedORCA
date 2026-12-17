from .ccst import CCSTServer
from .fedalign import FedAlignServer
from .fedavg import FedAvgServer
from .fediir import FedIIRServer
from .fedorca import FedORCAServer
from .fedprox import FedProxServer
from .fedspa import FedSPAServer
from .fedsr import FedSRServer
from .ga import GAServer

SERVERS = {"fedorca": FedORCAServer, "fedavg": FedAvgServer, "fedprox": FedProxServer, "fedsr": FedSRServer,
           "ga": GAServer, "fediir": FedIIRServer, "ccst": CCSTServer, "fedalign": FedAlignServer,
           "fedspa": FedSPAServer}
