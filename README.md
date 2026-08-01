# 302

> Follow the build as it happens in [`devlog/`](devlog/) — dated, plain-language
> writeups of what was built, what worked, and what didn't, each session.

**302** is an open-ended, long-term project to build a biologically-grounded
neural simulator entirely from scratch — starting from a single
mathematically real neuron and working up, phase by phase, to a simulation
of the *C. elegans* connectome. *C. elegans* has exactly 302 neurons, all of
which have been mapped; that's the name, and eventually the target.

The goal isn't just "simulate some neurons." It's to build the whole stack
by hand — membrane biophysics, synapses, network wiring, and eventually
behavior — well enough to reproduce real, documented behaviors from the real
documented nervous system of a real animal.

This is a research-style codebase, developed incrementally in public. Each
work session gets a dated entry in [`devlog/`](devlog/) describing what was
built, what worked, what didn't, and what was learned.

## Current phase

**Phase 1: single Hodgkin-Huxley neuron.** ✅ Working.

We implement the 1952 Hodgkin-Huxley equations directly (no
`neuron`/`brian2`/etc. — the point is to understand every term), simulate
membrane voltage under injected current, and validate that the model
reproduces the textbook signature of an excitable membrane: a hard spiking
threshold, full-height action potentials above it, and silence below it.

See [`devlog/2026-07-31-phase1-hodgkin-huxley.md`](devlog/2026-07-31-phase1-hodgkin-huxley.md).

**Phase 2: small networks of coupled neurons.** ✅ Working.

Two-neuron toy networks connected by a continuous kinetic chemical synapse
(excitatory or inhibitory, same equations, different reversal potential) or
a gap junction, integrated jointly with RK4 so synapse and neuron dynamics
stay consistent within every sub-step. Validated that excitation reliably
triggers postsynaptic spikes, inhibition suppresses spiking that would
otherwise happen from a real competing drive, and gap junctions measurably
depolarize a coupled neuron with no direct input of its own.

See [`devlog/2026-07-31-phase2-small-networks.md`](devlog/2026-07-31-phase2-small-networks.md)
for the full writeup, and the roadmap at the bottom for what's next
(Phase 3: multi-neuron structures and a first look at real connectome data).

## Project structure

```text
core/          Neuron & synapse math. Meant to be swappable/upgradeable —
               Phase 1 is Hodgkin-Huxley; later phases may add simplified
               models (e.g. integrate-and-fire) for large-scale network runs.
networks/      Wiring diagrams connecting neurons together. Starts with toy
               networks; later phases load real C. elegans connectome data.
experiments/   One folder per experiment/question, each with its own
               runnable script and (as they accumulate) its own findings.
devlog/        Dated markdown files, one per work session — the project's
               running research notebook.
tests/         Real unit tests for core model correctness.
```

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

(Or, without editable install: `pip install -r requirements.txt`.)

## Running things

Run the Phase 1 single-neuron experiment (produces a plot of voltage +
gating variables under a step current):

```bash
python -m experiments.phase1_single_neuron.run --current 10
```

Try a subthreshold current (no spike) vs. suprathreshold (spikes):

```bash
python -m experiments.phase1_single_neuron.run --current 0.5   # no spike
python -m experiments.phase1_single_neuron.run --current 10    # spikes
```

Tune channel conductances to see how spike shape changes:

```bash
python -m experiments.phase1_single_neuron.run --current 10 --g_na 80 --g_k 20
```

Run the Phase 2 two-neuron network experiment (plots both neurons' voltage
traces under the chosen coupling type):

```bash
python -m experiments.phase2_small_network.run --topology excitatory
python -m experiments.phase2_small_network.run --topology inhibitory
python -m experiments.phase2_small_network.run --topology gap
```

Plots are saved to `outputs/` (gitignored — regenerate anytime).

Run the test suite:

```bash
pytest
```

## License

MIT — see [`LICENSE`](LICENSE).
