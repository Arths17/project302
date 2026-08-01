"""
Phase 2 experiment: drive neuron 0 of a two-neuron toy network with a step
current and see how the coupling (excitatory / inhibitory / gap junction)
shapes neuron 1's response.

Usage:
    python -m experiments.phase2_small_network.run --topology excitatory
    python -m experiments.phase2_small_network.run --topology inhibitory
    python -m experiments.phase2_small_network.run --topology gap

Run from the repository root.
"""

import argparse
import os

import matplotlib.pyplot as plt

from core.hh_neuron import count_spikes
from networks.toy_networks import excitatory_pair, inhibitory_pair, gap_junction_pair


def make_step_current(amplitude: float, onset_ms: float, offset_ms: float):
    def I(t):
        return amplitude if onset_ms <= t < offset_ms else 0.0
    return I


TOPOLOGIES = {
    "excitatory": lambda weight: excitatory_pair(weight=weight),
    "inhibitory": lambda weight: inhibitory_pair(weight=weight),
    "gap": lambda weight: gap_junction_pair(g_gap=weight),
}


def run_and_plot(topology: str, weight: float, drive_current: float, background_current: float, outdir: str):
    net = TOPOLOGIES[topology](weight)

    duration_ms = 60.0
    dt = 0.01
    I_pre = make_step_current(amplitude=drive_current, onset_ms=5.0, offset_ms=45.0)
    I_post = make_step_current(amplitude=background_current, onset_ms=0.0, offset_ms=duration_ms)

    result = net.simulate(duration_ms=duration_ms, dt=dt, I_ext=[I_pre, I_post])
    spikes_pre = count_spikes(result["V"][:, 0])
    spikes_post = count_spikes(result["V"][:, 1])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(result["t"], result["V"][:, 0], label=f"neuron 0 (driven) — {spikes_pre} spikes", color="tab:blue")
    ax.plot(result["t"], result["V"][:, 1], label=f"neuron 1 (coupled) — {spikes_post} spikes", color="tab:red")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Membrane voltage (mV)")
    ax.set_title(
        f"Two-neuron network | topology = {topology} | weight = {weight} | "
        f"drive = {drive_current} uA/cm^2 on neuron 0, background = {background_current} on neuron 1"
    )
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, f"phase2_{topology}_w{weight}_bg{background_current}.png")
    fig.savefig(outpath, dpi=150)
    print(f"Saved plot to {outpath}")
    print(f"Neuron 0 spikes: {spikes_pre} | Neuron 1 spikes: {spikes_post}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Run a two-neuron HH network simulation.")
    parser.add_argument("--topology", choices=list(TOPOLOGIES.keys()), default="excitatory")
    parser.add_argument("--weight", type=float, default=0.5,
                         help="Synaptic weight (chemical) or gap conductance mS/cm^2 (gap)")
    parser.add_argument("--drive", type=float, default=10.0,
                         help="Step current amplitude on neuron 0 (uA/cm^2)")
    parser.add_argument("--background", type=float, default=0.0,
                         help="Constant background current on neuron 1 (uA/cm^2)")
    parser.add_argument("--outdir", type=str, default="outputs/phase2_small_network")
    args = parser.parse_args()

    run_and_plot(args.topology, args.weight, args.drive, args.background, args.outdir)


if __name__ == "__main__":
    main()
