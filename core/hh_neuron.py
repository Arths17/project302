"""
Hodgkin-Huxley single-compartment neuron model.

Implements the original 1952 equations (Hodgkin & Huxley, "A quantitative
description of membrane current and its application to conduction and
excitation in nerve"). Nothing here is imported from a neuroscience library —
the gating kinetics and the membrane equation are written out explicitly so
every term is traceable back to the paper.

Units, matching the original paper's convention:
    voltage       mV
    time          ms
    current       uA/cm^2
    conductance   mS/cm^2
    capacitance   uF/cm^2

Sign convention: V is the actual membrane potential (not V - V_rest), and the
rate functions below use the classic HH forms with V_rest = -65 mV baked into
the channel reversal potentials and half-activation voltages (the standard
"absolute voltage" reparameterization used in most modern textbooks and code,
e.g. Dayan & Abbott).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class HHParameters:
    """Biophysical constants for the squid giant axon at ~6.3C (HH 1952)."""

    C_m: float = 1.0       # membrane capacitance, uF/cm^2
    g_Na: float = 120.0    # max sodium conductance, mS/cm^2
    g_K: float = 36.0      # max potassium conductance, mS/cm^2
    g_L: float = 0.3       # leak conductance, mS/cm^2
    E_Na: float = 50.0     # sodium reversal potential, mV
    E_K: float = -77.0     # potassium reversal potential, mV
    E_L: float = -54.387   # leak reversal potential, mV


# --- Gating variable rate functions ---------------------------------------
#
# Each gate x in {m, h, n} relaxes toward a voltage-dependent steady state
# x_inf(V) with time constant tau_x(V), via the ODE:
#
#     dx/dt = alpha_x(V) * (1 - x) - beta_x(V) * x
#
# alpha_x(V) is the rate of the gate transitioning closed -> open;
# beta_x(V) is the rate open -> closed. These specific functional forms
# (a mix of linear and exponential terms) were fit by Hodgkin and Huxley
# directly to their voltage-clamp data on the squid giant axon — they are
# empirical, not derived from first principles.

def alpha_m(V):
    """Rate constant for Na+ activation gate (m) opening. Has a removable
    singularity at V = -40 mV (0/0), handled via its limit value of 1.0."""
    V = np.asarray(V, dtype=float)
    scalar_input = V.ndim == 0
    V = np.atleast_1d(V)
    denom = 1.0 - np.exp(-(V + 40.0) / 10.0)
    near_zero = np.abs(denom) < 1e-12
    denom_safe = np.where(near_zero, 1.0, denom)
    result = np.where(near_zero, 1.0, 0.1 * (V + 40.0) / denom_safe)
    return float(result[0]) if scalar_input else result


def beta_m(V):
    return 4.0 * np.exp(-(V + 65.0) / 18.0)


def alpha_h(V):
    return 0.07 * np.exp(-(V + 65.0) / 20.0)


def beta_h(V):
    return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))


def alpha_n(V):
    """Rate constant for K+ activation gate (n) opening. Has a removable
    singularity at V = -55 mV (0/0), handled via its limit value of 0.1."""
    V = np.asarray(V, dtype=float)
    scalar_input = V.ndim == 0
    V = np.atleast_1d(V)
    denom = 1.0 - np.exp(-(V + 55.0) / 10.0)
    near_zero = np.abs(denom) < 1e-12
    denom_safe = np.where(near_zero, 1.0, denom)
    result = np.where(near_zero, 0.1, 0.01 * (V + 55.0) / denom_safe)
    return float(result[0]) if scalar_input else result


def beta_n(V):
    return 0.125 * np.exp(-(V + 65.0) / 80.0)


def m_inf(V):
    a, b = alpha_m(V), beta_m(V)
    return a / (a + b)


def h_inf(V):
    a, b = alpha_h(V), beta_h(V)
    return a / (a + b)


def n_inf(V):
    a, b = alpha_n(V), beta_n(V)
    return a / (a + b)


class HHNeuron:
    """A single Hodgkin-Huxley compartment integrated with 4th-order Runge-Kutta.

    State vector: [V, m, h, n]
        V — membrane potential (mV)
        m — Na+ activation gate probability [0, 1]
        h — Na+ inactivation gate probability [0, 1]
        n — K+ activation gate probability [0, 1]
    """

    def __init__(self, params: HHParameters | None = None, V_rest: float = -65.0):
        self.p = params or HHParameters()
        self.V_rest = V_rest
        # Initialize gates at their steady-state values for V_rest, so the
        # neuron starts in equilibrium rather than relaxing for the first
        # few ms of every simulation.
        self.state = np.array([
            V_rest,
            m_inf(V_rest),
            h_inf(V_rest),
            n_inf(V_rest),
        ])

    def _derivatives(self, state: np.ndarray, I_ext: float) -> np.ndarray:
        V, m, h, n = state
        p = self.p

        # Ionic currents: each channel's current is its conductance
        # (max conductance * gating variables) times the driving force
        # (V - E_ion). This is Ohm's law applied per-channel.
        I_Na = p.g_Na * (m ** 3) * h * (V - p.E_Na)
        I_K = p.g_K * (n ** 4) * (V - p.E_K)
        I_L = p.g_L * (V - p.E_L)

        # Membrane equation: capacitive current balances injected current
        # against the sum of ionic currents (Kirchhoff's current law for
        # the membrane patch).
        dVdt = (I_ext - I_Na - I_K - I_L) / p.C_m

        dmdt = alpha_m(V) * (1 - m) - beta_m(V) * m
        dhdt = alpha_h(V) * (1 - h) - beta_h(V) * h
        dndt = alpha_n(V) * (1 - n) - beta_n(V) * n

        return np.array([dVdt, dmdt, dhdt, dndt])

    def step(self, dt: float, I_ext: float) -> np.ndarray:
        """Advance the neuron by one timestep using classical RK4."""
        s = self.state
        k1 = self._derivatives(s, I_ext)
        k2 = self._derivatives(s + 0.5 * dt * k1, I_ext)
        k3 = self._derivatives(s + 0.5 * dt * k2, I_ext)
        k4 = self._derivatives(s + dt * k3, I_ext)
        self.state = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return self.state

    def simulate(self, duration_ms: float, dt: float, I_ext) -> dict:
        """Run a full simulation.

        Args:
            duration_ms: total simulated time in ms.
            dt: integration timestep in ms (0.01 ms is a safe default —
                the fast Na+ activation kinetics need small steps for
                RK4 to stay stable and accurate).
            I_ext: either a constant float (uA/cm^2), or a callable
                t_ms -> current, for time-varying stimuli.

        Returns:
            dict with keys 't', 'V', 'm', 'h', 'n', 'I' (all numpy arrays).
        """
        n_steps = int(round(duration_ms / dt))
        t = np.arange(n_steps + 1) * dt

        if callable(I_ext):
            I_fn = I_ext
        else:
            I_fn = lambda _t: I_ext

        V = np.empty(n_steps + 1)
        m = np.empty(n_steps + 1)
        h = np.empty(n_steps + 1)
        n = np.empty(n_steps + 1)
        I = np.empty(n_steps + 1)

        V[0], m[0], h[0], n[0] = self.state
        I[0] = I_fn(t[0])

        for i in range(n_steps):
            I_i = I_fn(t[i])
            self.step(dt, I_i)
            V[i + 1], m[i + 1], h[i + 1], n[i + 1] = self.state
            I[i + 1] = I_fn(t[i + 1])

        return {"t": t, "V": V, "m": m, "h": h, "n": n, "I": I}


def count_spikes(V: np.ndarray, threshold: float = 0.0) -> int:
    """Count upward threshold crossings in a voltage trace — a simple,
    standard way to detect action potentials without full spike-shape
    analysis."""
    above = V > threshold
    crossings = np.diff(above.astype(int))
    return int(np.sum(crossings == 1))
