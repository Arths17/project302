import numpy as np
import pytest

from core.hh_neuron import HHNeuron, HHParameters, count_spikes


def _run_step_current(amplitude: float, duration_ms: float = 50.0, dt: float = 0.01):
    neuron = HHNeuron()

    def I(t):
        return amplitude if 5.0 <= t < 35.0 else 0.0

    return neuron.simulate(duration_ms=duration_ms, dt=dt, I_ext=I)


def test_resting_state_is_stable_with_no_input():
    """With zero input current, a neuron initialized at rest should stay
    near rest — no spontaneous spiking."""
    neuron = HHNeuron()
    result = neuron.simulate(duration_ms=50.0, dt=0.01, I_ext=0.0)
    assert np.max(result["V"]) < -50.0
    assert count_spikes(result["V"]) == 0


def test_suprathreshold_current_produces_a_spike():
    """A strong step current should trigger at least one clear action
    potential (V crossing well above 0 mV)."""
    result = _run_step_current(amplitude=10.0)
    assert np.max(result["V"]) > 30.0
    assert count_spikes(result["V"]) >= 1


def test_subthreshold_current_produces_no_spike():
    """A weak step current should only produce a small graded depolarization,
    not a full action potential."""
    result = _run_step_current(amplitude=0.5)
    assert np.max(result["V"]) < 0.0
    assert count_spikes(result["V"]) == 0


def test_stronger_current_increases_firing_rate():
    """Increasing injected current should not decrease the number of spikes
    produced over a fixed window (monotonic-ish f-I relationship at these
    amplitudes)."""
    low = _run_step_current(amplitude=8.0)
    high = _run_step_current(amplitude=30.0)
    assert count_spikes(high["V"]) >= count_spikes(low["V"])


def test_gating_variables_stay_bounded():
    """m, h, n are probabilities and must stay within [0, 1] throughout
    the simulation, including during a spike."""
    result = _run_step_current(amplitude=10.0)
    for gate in ("m", "h", "n"):
        assert np.all(result[gate] >= -1e-6)
        assert np.all(result[gate] <= 1.0 + 1e-6)


def test_reducing_sodium_conductance_raises_threshold():
    """Lowering g_Na should make the neuron harder to excite — a moderate
    current that spikes at default conductance should fail to spike (or
    spike less) once g_Na is drastically reduced."""
    default_result = _run_step_current(amplitude=10.0)

    neuron = HHNeuron(params=HHParameters(g_Na=5.0))

    def I(t):
        return 10.0 if 5.0 <= t < 35.0 else 0.0

    low_gna_result = neuron.simulate(duration_ms=50.0, dt=0.01, I_ext=I)

    assert count_spikes(default_result["V"]) >= 1
    assert count_spikes(low_gna_result["V"]) == 0


def test_simulate_returns_expected_array_lengths():
    dt = 0.01
    duration = 20.0
    result = HHNeuron().simulate(duration_ms=duration, dt=dt, I_ext=5.0)
    expected_len = int(round(duration / dt)) + 1
    for key in ("t", "V", "m", "h", "n", "I"):
        assert len(result[key]) == expected_len
