"""
A network of Hodgkin-Huxley neurons coupled by chemical synapses and/or
gap junctions, integrated jointly as a single ODE system.

Everything is integrated together (not neuron-by-neuron, then coupled
loosely) so that RK4 sees the true joint dynamics — a chemical synapse's
release variable and a postsynaptic neuron's gates all evolve consistently
within each RK4 sub-step, rather than lagging by a full timestep like a
naive "simulate each neuron, then exchange currents" scheme would.

State vector layout:
    [ V_0, m_0, h_0, n_0, V_1, m_1, h_1, n_1, ..., g_0, g_1, ... ]
      \\_____ one block of 4 per neuron _____/  \\_ one scalar per
                                                    chemical synapse _/

Gap junctions have no internal state (they're instantaneous, resistive) so
they don't add entries to the state vector — they only contribute directly
to the dV/dt terms of the two neurons they connect.
"""

from dataclasses import dataclass, field
from typing import Callable, Union

import numpy as np

from core.hh_neuron import HHParameters, alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n, m_inf, h_inf, n_inf
from core.synapse import (
    ChemicalSynapseParams,
    GapJunctionParams,
    synapse_gating_derivative,
    chemical_synaptic_current,
    gap_junction_current,
)

CurrentInput = Union[float, Callable[[float], float]]


@dataclass
class ChemicalConnection:
    pre: int
    post: int
    params: ChemicalSynapseParams


@dataclass
class GapConnection:
    a: int
    b: int
    params: GapJunctionParams


@dataclass
class HHNetwork:
    neuron_params: list[HHParameters] = field(default_factory=list)
    chemical: list[ChemicalConnection] = field(default_factory=list)
    gap: list[GapConnection] = field(default_factory=list)
    V_rest: float = -65.0

    @property
    def n_neurons(self) -> int:
        return len(self.neuron_params)

    @property
    def n_synapses(self) -> int:
        return len(self.chemical)

    def add_neuron(self, params: HHParameters | None = None) -> int:
        """Add a neuron, returning its index for use in connect calls."""
        self.neuron_params.append(params or HHParameters())
        return len(self.neuron_params) - 1

    def connect_chemical(self, pre: int, post: int, params: ChemicalSynapseParams) -> int:
        self.chemical.append(ChemicalConnection(pre=pre, post=post, params=params))
        return len(self.chemical) - 1

    def connect_gap(self, a: int, b: int, params: GapJunctionParams) -> int:
        self.gap.append(GapConnection(a=a, b=b, params=params))
        return len(self.gap) - 1

    def _initial_state(self) -> np.ndarray:
        neuron_block = []
        for _ in self.neuron_params:
            neuron_block.extend([self.V_rest, m_inf(self.V_rest), h_inf(self.V_rest), n_inf(self.V_rest)])
        synapse_block = [0.0 for _ in self.chemical]
        return np.array(neuron_block + synapse_block, dtype=float)

    def _derivatives(self, state: np.ndarray, t: float, I_ext_fns: list) -> np.ndarray:
        N = self.n_neurons
        deriv = np.zeros_like(state)

        V = state[0:4 * N:4]
        m = state[1:4 * N:4]
        h = state[2:4 * N:4]
        n = state[3:4 * N:4]
        g = state[4 * N:]

        # Ionic + external currents per neuron (independent of coupling).
        I_syn_total = np.zeros(N)
        for idx, conn in enumerate(self.chemical):
            I = chemical_synaptic_current(g[idx], V[conn.post], conn.params)
            I_syn_total[conn.post] += I

        I_gap_total = np.zeros(N)
        for conn in self.gap:
            I = gap_junction_current(V[conn.a], V[conn.b], conn.params)
            I_gap_total[conn.b] += I
            I_gap_total[conn.a] -= I  # equal and opposite for the other side

        for i, p in enumerate(self.neuron_params):
            I_Na = p.g_Na * (m[i] ** 3) * h[i] * (V[i] - p.E_Na)
            I_K = p.g_K * (n[i] ** 4) * (V[i] - p.E_K)
            I_L = p.g_L * (V[i] - p.E_L)
            I_ext = I_ext_fns[i](t)

            dVdt = (I_ext - I_Na - I_K - I_L - I_syn_total[i] + I_gap_total[i]) / p.C_m
            dmdt = alpha_m(V[i]) * (1 - m[i]) - beta_m(V[i]) * m[i]
            dhdt = alpha_h(V[i]) * (1 - h[i]) - beta_h(V[i]) * h[i]
            dndt = alpha_n(V[i]) * (1 - n[i]) - beta_n(V[i]) * n[i]

            deriv[4 * i + 0] = dVdt
            deriv[4 * i + 1] = dmdt
            deriv[4 * i + 2] = dhdt
            deriv[4 * i + 3] = dndt

        for idx, conn in enumerate(self.chemical):
            deriv[4 * N + idx] = synapse_gating_derivative(g[idx], V[conn.pre], conn.params)

        return deriv

    def simulate(self, duration_ms: float, dt: float, I_ext) -> dict:
        """Run the network forward.

        Args:
            duration_ms: total simulated time in ms.
            dt: integration timestep in ms.
            I_ext: either a single value/callable applied to every neuron,
                or a list with one entry (float or callable) per neuron.

        Returns:
            dict with 't' (array), 'V' (n_steps+1 x n_neurons array), and
            'g' (n_steps+1 x n_synapses array, empty if no chemical synapses).
        """
        N = self.n_neurons
        if isinstance(I_ext, list):
            I_ext_fns = [f if callable(f) else (lambda _t, val=f: val) for f in I_ext]
        else:
            single = I_ext if callable(I_ext) else (lambda _t, val=I_ext: val)
            I_ext_fns = [single] * N

        n_steps = int(round(duration_ms / dt))
        t = np.arange(n_steps + 1) * dt

        state = self._initial_state()
        V_trace = np.empty((n_steps + 1, N))
        g_trace = np.empty((n_steps + 1, self.n_synapses))

        def record(s, i):
            V_trace[i] = s[0:4 * N:4]
            if self.n_synapses:
                g_trace[i] = s[4 * N:]

        record(state, 0)

        for i in range(n_steps):
            k1 = self._derivatives(state, t[i], I_ext_fns)
            k2 = self._derivatives(state + 0.5 * dt * k1, t[i] + 0.5 * dt, I_ext_fns)
            k3 = self._derivatives(state + 0.5 * dt * k2, t[i] + 0.5 * dt, I_ext_fns)
            k4 = self._derivatives(state + dt * k3, t[i] + dt, I_ext_fns)
            state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            record(state, i + 1)

        return {"t": t, "V": V_trace, "g": g_trace}
