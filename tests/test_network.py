import numpy as np

from core.hh_neuron import count_spikes
from networks.toy_networks import excitatory_pair, inhibitory_pair, gap_junction_pair


def _drive(amplitude, onset=5.0, offset=45.0):
    def I(t):
        return amplitude if onset <= t < offset else 0.0
    return I


def test_excitatory_synapse_triggers_postsynaptic_spike():
    """A strongly-driven presynaptic neuron, through a strong excitatory
    synapse, should be able to make an otherwise-quiescent postsynaptic
    neuron spike, even though neuron 1 receives zero direct current."""
    net = excitatory_pair(weight=0.8)
    result = net.simulate(duration_ms=60.0, dt=0.01, I_ext=[_drive(15.0), 0.0])
    assert count_spikes(result["V"][:, 0]) >= 1
    assert count_spikes(result["V"][:, 1]) >= 1


def test_zero_weight_synapse_does_not_couple_neurons():
    """With synaptic weight 0, neuron 1 should behave exactly as an
    isolated neuron with no input — i.e. stay at rest."""
    net = excitatory_pair(weight=0.0)
    result = net.simulate(duration_ms=60.0, dt=0.01, I_ext=[_drive(15.0), 0.0])
    assert count_spikes(result["V"][:, 0]) >= 1
    assert count_spikes(result["V"][:, 1]) == 0
    assert np.max(result["V"][:, 1]) < -50.0


def test_inhibitory_synapse_suppresses_postsynaptic_spiking():
    """Neuron 1 given a constant background current strong enough to spike
    on its own should fire less (or not at all) once a spiking presynaptic
    neuron inhibits it, compared to the same background with no inhibition."""
    background = 10.0

    net_uncoupled = excitatory_pair(weight=0.0)
    baseline = net_uncoupled.simulate(duration_ms=60.0, dt=0.01, I_ext=[0.0, background])
    baseline_spikes = count_spikes(baseline["V"][:, 1])

    net_inhibited = inhibitory_pair(weight=1.2)
    inhibited = net_inhibited.simulate(duration_ms=60.0, dt=0.01, I_ext=[_drive(15.0), background])
    inhibited_spikes = count_spikes(inhibited["V"][:, 1])

    assert baseline_spikes >= 1
    assert inhibited_spikes < baseline_spikes


def test_gap_junction_pulls_subthreshold_neuron_up():
    """A subthreshold-driven presynaptic neuron coupled via a gap junction
    should measurably depolarize an otherwise-unstimulated postsynaptic
    neuron, compared to no coupling at all."""
    drive = _drive(3.0)

    net_coupled = gap_junction_pair(g_gap=0.5)
    coupled = net_coupled.simulate(duration_ms=60.0, dt=0.01, I_ext=[drive, 0.0])

    net_isolated = gap_junction_pair(g_gap=0.0)
    isolated = net_isolated.simulate(duration_ms=60.0, dt=0.01, I_ext=[drive, 0.0])

    assert np.max(coupled["V"][:, 1]) > np.max(isolated["V"][:, 1]) + 0.5


def test_network_state_stays_bounded_with_no_input():
    """A fully unstimulated two-neuron network (any topology) should sit
    quietly at rest indefinitely."""
    net = excitatory_pair(weight=0.5)
    result = net.simulate(duration_ms=60.0, dt=0.01, I_ext=0.0)
    assert np.all(result["V"] < -50.0)
    assert count_spikes(result["V"][:, 0]) == 0
    assert count_spikes(result["V"][:, 1]) == 0


def test_synapse_gating_variable_bounded():
    net = excitatory_pair(weight=0.8)
    result = net.simulate(duration_ms=60.0, dt=0.01, I_ext=[_drive(15.0), 0.0])
    g = result["g"][:, 0]
    assert np.all(g >= -1e-6)
    assert np.all(g <= 1.0 + 1e-6)
