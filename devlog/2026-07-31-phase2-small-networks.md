# 2026-07-31 — Phase 2: coupling neurons into small networks

Second entry, same day as Phase 1 — momentum was good, so I kept going.
Phase 1 gave us one neuron that spikes correctly. Phase 2's job was to get
two neurons *talking to each other* correctly, in the three ways that will
matter later for a real nervous system: chemical excitation, chemical
inhibition, and electrical (gap junction) coupling. *C. elegans* uses all
three extensively, so all three needed to work before moving toward real
connectome data.

## The synapse model

The obvious way to model a synapse is: watch the presynaptic neuron for a
spike, and when one happens, schedule a jump in the postsynaptic
conductance. That's how a lot of textbook implementations do it. I didn't
do it that way, for a specific reason: this project integrates everything
with RK4, which evaluates the system's derivatives at several sub-steps
*within* a single timestep. Discrete spike detection doesn't fit cleanly
into that — you either need extra state to track "did a spike happen since
the last check," or you accept that the conductance jump is slightly
misaligned with the sub-steps RK4 actually evaluates.

Instead I used a continuous kinetic model (this style goes back to
Destexhe, Mainen & Sejnowski in the early 90s): transmitter release is a
smooth sigmoid function of the presynaptic voltage itself, not a discrete
event.

```
T(V_pre) = 1 / (1 + exp(-(V_pre - V_thresh) / k))
dg/dt = alpha * T(V_pre) * (1 - g) - beta * g
I_syn = weight * g * (V_post - E_syn)
```

`T(V_pre)` is ~0 while the presynaptic neuron sits near rest, and rises
toward 1 as it depolarizes past threshold — so it behaves like a spike
detector without literally being one. `g` is the fraction of postsynaptic
receptors currently bound, relaxing toward `T(V_pre)` with rise rate `alpha`
and decay rate `beta`. The resulting current has the exact same form as the
ionic currents from Phase 1 — conductance times driving force — which is
why it slots into the neuron's `dV/dt` the same way `I_Na` or `I_K` does.

The one parameter that actually decides whether a synapse is excitatory or
inhibitory is `E_syn`, the reversal potential: near 0 mV, the synapse always
pushes `V_post` up toward 0 (excitatory); at something very negative like
-80 mV, it always pushes `V_post` down toward -80, well below spike
threshold (inhibitory). Same equations, same code path, different constant
— which is a nice reflection of how real biology does it too (it's the ion
selectivity of the receptor, not some separate "inhibitory mechanism," that
determines the sign).

**Gap junctions** are simpler — no receptor kinetics, just a direct
resistive coupling between two membrane voltages:

```
I_gap_into_post = g_gap * (V_pre - V_post)
```

with the same current subtracted (sign-flipped) from the presynaptic side,
since charge flowing into one compartment through the junction has to be
leaving the other. No new state variables needed — it's stateless, so it's
just an extra term in each neuron's own `dV/dt`.

## Wiring it together

The tricky design decision was how to integrate a *network* of neurons with
RK4, not just one neuron. The naive approach — step neuron A, then step
neuron B using A's just-updated voltage — introduces a one-timestep lag
that's basically a hidden Euler step smuggled into an otherwise 4th-order
integrator. Instead, `networks/network.py` builds one combined state vector
covering every neuron's `(V, m, h, n)` and every chemical synapse's `g`, and
computes the derivative of the *entire system* at once. RK4 then treats the
whole network as a single, larger dynamical system — which is the
mathematically correct way to do it, and it's what real neuroscience
simulators (NEURON, Brian2) do under the hood too, just with far more
neurons.

## What we built

- `core/synapse.py` — the kinetic chemical synapse and the gap junction,
  as described above, with `excitatory_defaults()` / `inhibitory_defaults()`
  convenience constructors (same kinetics, different `E_syn`).
- `networks/network.py` — `HHNetwork`, holding a list of neurons and
  connections, with joint-state RK4 integration.
- `networks/toy_networks.py` — three two-neuron constructors:
  `excitatory_pair()`, `inhibitory_pair()`, `gap_junction_pair()`.
- `experiments/phase2_small_network/run.py` — drives neuron 0 with a step
  current, plots both neurons' voltage traces under whichever topology is
  selected via `--topology`.
- `tests/test_network.py` — six tests, the ones I trust most being: a
  strongly-driven presynaptic neuron makes an *undriven* postsynaptic
  neuron spike through excitation (weight=0 doesn't); a spiking presynaptic
  neuron suppresses a postsynaptic neuron's *own* background-driven spiking
  through inhibition, compared to the same background with no inhibitory
  input; and a gap junction measurably depolarizes a coupled neuron compared
  to an isolated one, even though nothing is directly driving it.

All 13 tests pass (7 from Phase 1 + 6 new). Running the excitatory topology
at drive=15, weight=0.8 shows neuron 1 spiking once for every one of neuron
0's four spikes, each with a short synaptic delay (~1 ms) — one-for-one
transmission, no bursts or dropped spikes, which is what you'd want to see
before trusting the synapse in a bigger network. The inhibitory topology is
even more informative: neuron 1 gets a 10 uA/cm² background current strong
enough to spike repeatedly on its own, and does fire once early on — but the
moment neuron 0 starts firing at t=5ms and inhibiting it, neuron 1 gets
pinned near -60 mV for the rest of the run, well below its own spiking
threshold, despite the unchanged background drive still pushing on it the
whole time. That's the inhibition actually winning a tug-of-war against a
real excitatory drive, not just "no spikes because nothing's happening."

## What was fiddly

Getting the sign conventions right for gap junction current took a couple
of wrong turns on paper before coding — it's easy to accidentally write
both neurons "pulling" in the same direction instead of toward each other,
which would violate charge conservation. Writing it as one current computed
once (`V_from - V_to`) and applied with opposite signs to the two sides,
rather than as two separately-derived formulas, made it obviously symmetric
and harder to get wrong.

## Phase 3 (proposed, not yet built)

With two-neuron coupling validated in all three connection types, the next
phase is scaling up *structure* before scaling up *biological accuracy*:

1. **Small networks with more than 2 neurons** — e.g. a 3-neuron
   feedforward chain, and a simple feedback loop (A excites B, B inhibits
   A) — to check the network integration approach holds up as connections
   multiply, and to see qualitatively different dynamics emerge (e.g.
   oscillation from a feedback loop) purely from wiring, not from changing
   any single neuron's parameters.
2. **Synaptic delay** — right now, coupling is instantaneous except for the
   synapse's own rise/decay kinetics. Real axons have conduction delay.
   Worth deciding whether that's needed before connectome data (it probably
   matters more once network size and loop structure grow).
3. **Start looking at real C. elegans connectome data** — figure out what
   format is available (e.g. the classic White et al. wiring diagram, or
   more recent datasets), and what a minimal loader into `networks/` would
   look like, without yet trying to simulate the whole thing.
4. **New experiment folder** — `experiments/phase3_multi_neuron/` — testing
   whatever structural questions come out of (1), before touching real data.
