"""
Small, hand-wired two-neuron networks for testing that coupling behaves
correctly before moving to anything connectome-scale.
"""

from core.hh_neuron import HHParameters
from core.synapse import excitatory_defaults, inhibitory_defaults, GapJunctionParams
from networks.network import HHNetwork


def excitatory_pair(weight: float = 0.5) -> HHNetwork:
    """Neuron 0 --excitatory--> neuron 1."""
    net = HHNetwork()
    pre = net.add_neuron(HHParameters())
    post = net.add_neuron(HHParameters())
    net.connect_chemical(pre, post, excitatory_defaults(weight=weight))
    return net


def inhibitory_pair(weight: float = 0.5) -> HHNetwork:
    """Neuron 0 --inhibitory--> neuron 1."""
    net = HHNetwork()
    pre = net.add_neuron(HHParameters())
    post = net.add_neuron(HHParameters())
    net.connect_chemical(pre, post, inhibitory_defaults(weight=weight))
    return net


def gap_junction_pair(g_gap: float = 0.3) -> HHNetwork:
    """Neuron 0 <--gap junction--> neuron 1 (symmetric electrical coupling)."""
    net = HHNetwork()
    a = net.add_neuron(HHParameters())
    b = net.add_neuron(HHParameters())
    net.connect_gap(a, b, GapJunctionParams(g_gap=g_gap))
    return net
