"""
Phase 1 experiment: simulate a single Hodgkin-Huxley neuron under a step
current injection, and plot the voltage trace alongside the gating
variables (m, h, n).

Usage:
    python -m experiments.phase1_single_neuron.run
    python -m experiments.phase1_single_neuron.run --current 10
    python -m experiments.phase1_single_neuron.run --g_na 100 --g_k 20

Run from the repository root.
"""

import argparse
import os

import matplotlib.pyplot as plt

from core.hh_neuron import HHNeuron, HHParameters, count_spikes


def make_step_current(amplitude: float, onset_ms: float, offset_ms: float):
    def I(t):
        return amplitude if onset_ms <= t < offset_ms else 0.0
    return I


def run_and_plot(current_uA_cm2: float, g_na: float, g_k: float, outdir: str):
    params = HHParameters(g_Na=g_na, g_K=g_k)
    neuron = HHNeuron(params=params)

    duration_ms = 50.0
    dt = 0.01
    I_fn = make_step_current(amplitude=current_uA_cm2, onset_ms=5.0, offset_ms=35.0)

    result = neuron.simulate(duration_ms=duration_ms, dt=dt, I_ext=I_fn)
    n_spikes = count_spikes(result["V"])

    fig, (ax_v, ax_gates, ax_i) = plt.subplots(
        3, 1, figsize=(9, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 2, 1]},
    )

    ax_v.plot(result["t"], result["V"], color="black", linewidth=1.2)
    ax_v.set_ylabel("Membrane voltage (mV)")
    ax_v.set_title(
        f"HH neuron | I = {current_uA_cm2} uA/cm^2 | "
        f"g_Na = {g_na}, g_K = {g_k} mS/cm^2 | spikes detected: {n_spikes}"
    )
    ax_v.axhline(0, color="gray", linestyle=":", linewidth=0.8)

    ax_gates.plot(result["t"], result["m"], label="m (Na+ activation)", color="tab:red")
    ax_gates.plot(result["t"], result["h"], label="h (Na+ inactivation)", color="tab:orange")
    ax_gates.plot(result["t"], result["n"], label="n (K+ activation)", color="tab:blue")
    ax_gates.set_ylabel("Gating variable")
    ax_gates.set_ylim(-0.05, 1.05)
    ax_gates.legend(loc="upper right", fontsize=8)

    ax_i.plot(result["t"], result["I"], color="tab:green")
    ax_i.set_ylabel("I_ext\n(uA/cm^2)")
    ax_i.set_xlabel("Time (ms)")

    fig.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(
        outdir, f"hh_trace_I{current_uA_cm2}_gNa{g_na}_gK{g_k}.png"
    )
    fig.savefig(outpath, dpi=150)
    print(f"Saved plot to {outpath}")
    print(f"Spikes detected: {n_spikes}")

    return result, n_spikes


def main():
    parser = argparse.ArgumentParser(description="Run a single HH neuron simulation.")
    parser.add_argument("--current", type=float, default=10.0,
                         help="Injected step current in uA/cm^2 (default: 10.0)")
    parser.add_argument("--g_na", type=float, default=120.0,
                         help="Max sodium conductance in mS/cm^2 (default: 120.0)")
    parser.add_argument("--g_k", type=float, default=36.0,
                         help="Max potassium conductance in mS/cm^2 (default: 36.0)")
    parser.add_argument("--outdir", type=str, default="outputs/phase1_single_neuron",
                         help="Directory to save plots to")
    args = parser.parse_args()

    run_and_plot(args.current, args.g_na, args.g_k, args.outdir)


if __name__ == "__main__":
    main()
