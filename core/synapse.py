"""
Synapse models for connecting Hodgkin-Huxley neurons into networks.

Two kinds of coupling:

1. Chemical synapse (kinetic/Destexhe-style conductance model). Instead of
   detecting discrete presynaptic spikes and scheduling a conductance jump
   (which complicates joint ODE integration), transmitter release is driven
   continuously by a sigmoid of presynaptic voltage — high near/above spike
   threshold, ~0 at rest. This keeps the whole network, gates and synapses
   alike, as one smooth system integrable with plain RK4:

       dg/dt = alpha * T(V_pre) * (1 - g) - beta * g
       T(V_pre) = 1 / (1 + exp(-(V_pre - V_thresh) / k))

   `alpha` sets the rise rate (transmitter binding), `beta` the decay rate
   (unbinding/reuptake) once the presynaptic voltage drops back down. The
   resulting current on the postsynaptic neuron is standard conductance-based
   synaptic current:

       I_syn = weight * g * (V_post - E_syn)

   E_syn near 0 mV gives an excitatory synapse (drives V_post up towards 0);
   E_syn very negative (e.g. -80 mV) gives inhibitory (drives V_post down,
   since it can never depolarize past a very negative reversal potential).

2. Gap junction (electrical synapse) — direct resistive coupling, no
   dynamics of its own:

       I_gap_into_post = g_gap * (V_pre - V_post)

   symmetric: the same current (with sign flipped) is subtracted from the
   presynaptic neuron's balance. *C. elegans* relies heavily on gap
   junctions alongside chemical synapses, so both are needed going forward.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class ChemicalSynapseParams:
    weight: float = 1.0       # scales max conductance, mS/cm^2 (per unit g)
    E_syn: float = 0.0        # reversal potential, mV (0 ~ excitatory, -80 ~ inhibitory)
    alpha: float = 12.0       # transmitter binding rate, 1/ms
    beta: float = 0.1         # transmitter unbinding rate, 1/ms
    V_thresh: float = -20.0   # presynaptic voltage for half-maximal release, mV
    k: float = 2.0            # steepness of the release sigmoid, mV


@dataclass
class GapJunctionParams:
    g_gap: float = 0.1        # coupling conductance, mS/cm^2


def excitatory_defaults(weight: float = 1.0) -> ChemicalSynapseParams:
    return ChemicalSynapseParams(weight=weight, E_syn=0.0, alpha=12.0, beta=0.1)


def inhibitory_defaults(weight: float = 1.0) -> ChemicalSynapseParams:
    return ChemicalSynapseParams(weight=weight, E_syn=-80.0, alpha=12.0, beta=0.1)


def release_fraction(V_pre, params: ChemicalSynapseParams):
    """Sigmoidal transmitter release T(V_pre), in [0, 1]."""
    return 1.0 / (1.0 + np.exp(-(V_pre - params.V_thresh) / params.k))


def synapse_gating_derivative(g, V_pre, params: ChemicalSynapseParams):
    T = release_fraction(V_pre, params)
    return params.alpha * T * (1.0 - g) - params.beta * g


def chemical_synaptic_current(g, V_post, params: ChemicalSynapseParams):
    """Current flowing into the postsynaptic neuron's ionic-current balance
    (same sign convention as I_Na/I_K/I_L — positive value is subtracted
    from dV/dt)."""
    return params.weight * g * (V_post - params.E_syn)


def gap_junction_current(V_from, V_to, params: GapJunctionParams):
    """Current flowing from `V_from` into the compartment at `V_to`."""
    return params.g_gap * (V_from - V_to)
