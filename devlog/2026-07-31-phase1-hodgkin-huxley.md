# 2026-07-31 — Phase 1: a single Hodgkin-Huxley neuron

This is the first entry in the devlog for **302**, a project to build a
biological neural simulator from scratch, in phases, eventually working up
to a simulation of the *C. elegans* nervous system (302 neurons, fully
mapped — hence the name).

Today's goal was narrow on purpose: get one neuron working, and get it
*right*, before touching anything about networks or connectomes.

## What is Hodgkin-Huxley, actually?

In 1952, Alan Hodgkin and Andrew Huxley published a model describing how a
neuron's membrane voltage changes over time, based on experiments they'd run
on the giant axon of a squid (squid axons are unusually large, which made
them possible to stick electrodes into with 1950s equipment). The model won
them a Nobel Prize in 1963, and it's still the reference model for how a
real spike — an action potential — is physically generated. Almost every
more "modern" spiking neuron model is either a simplification of this or a
variant of it.

The physical picture is this: a neuron's membrane separates two conductive
fluids (inside and outside the cell) that have different concentrations of
charged ions — mainly sodium (Na⁺) and potassium (K⁺). Because the
concentrations differ, there's a voltage across the membrane, and that
voltage changes depending on how easily each type of ion can cross. The
membrane has protein channels that let specific ions through, and critically,
**those channels open and close depending on the voltage itself.** That
voltage-dependence is what makes a spike possible: it creates a feedback
loop.

Here's that feedback loop in words:

1. Some inward current nudges the voltage up a little (depolarization).
2. Sodium channels are voltage-sensitive and start opening in response.
3. Open sodium channels let *more* positive charge flow in, which
   depolarizes the membrane further, which opens *more* sodium channels.
4. This runs away explosively — that's the upstroke of the spike.
5. Two things eventually stop it: the sodium channels have a *second* gate
   that slowly closes in response to depolarization (inactivation), and
   separately, potassium channels — which are slower to respond — start
   opening and let positive charge back out, pushing the voltage back down.
6. The potassium channels overshoot a bit before closing again, causing a
   brief dip below resting voltage (the "afterhyperpolarization"), and then
   everything relaxes back to rest.

That's the entire action potential: a fast positive feedback loop (sodium
inrush) followed by two negative feedback processes (sodium inactivation and
potassium outflow) that shut it back down.

## What the equations physically mean

HH models this with four coupled differential equations. One tracks the
membrane voltage `V`; the other three track the *fraction of channels open*
for each gating process, as numbers between 0 and 1.

**The membrane equation** (this is just Kirchhoff's current law applied to
a patch of membrane — current in equals current used to charge the membrane
plus current that leaks out through channels):

```
C_m * dV/dt = I_ext - I_Na - I_K - I_L
```

`C_m` is the membrane's capacitance (how much charge it takes to change its
voltage by 1 mV — membranes act like capacitors because they're thin
insulators separating charge). `I_ext` is whatever current we're injecting
experimentally. `I_Na`, `I_K`, `I_L` are the ionic currents flowing through
sodium channels, potassium channels, and a generic "leak" (channels that are
always slightly open, not voltage-gated).

**Each ionic current** is Ohm's law, current = conductance × voltage
difference, but with a conductance that isn't fixed — it depends on how many
channels are currently open:

```
I_Na = g_Na * m^3 * h * (V - E_Na)
I_K  = g_K  * n^4     * (V - E_K)
I_L  = g_L  * (V - E_L)
```

`g_Na` and `g_K` are the *maximum possible* conductances (all channels open).
`E_Na` and `E_K` are each ion's reversal potential — the voltage at which
that particular ion has no net driving force, set by its concentration
gradient (via the Nernst equation, which we didn't need to touch directly
here since HH already fit these as constants for the squid axon). `m`, `h`,
and `n` are the gating variables — `m` and `n` are activation gates (they
open with depolarization), `h` is the sodium inactivation gate (it closes
with depolarization). The `m^3` and `n^4` exponents aren't arbitrary
tuning — HH found empirically that raising these fractions to those powers
best matched the observed shape of the current, which is consistent with a
channel needing multiple independent sub-units to align before it conducts.

**Each gate relaxes toward a voltage-dependent target** at its own rate:

```
dx/dt = alpha_x(V) * (1 - x) - beta_x(V) * x        for x in {m, h, n}
```

`alpha_x(V)` is the rate of a closed gate opening; `beta_x(V)` is the rate of
an open gate closing. Both are functions of voltage that Hodgkin and Huxley
fit directly to their voltage-clamp recordings — they're empirical curve
fits, not derived from any deeper theory, which is part of why the model has
held up so well: it's not committed to a specific mechanistic story about
*why* channels behave this way, just an accurate description of *how* they
behave. Later structural biology mostly vindicated the picture, but the
model didn't need to wait for it.

## What we built

- `core/hh_neuron.py` — the model itself. `HHParameters` holds the
  biophysical constants (conductances, reversal potentials, capacitance).
  `HHNeuron` holds the state (`V, m, h, n`) and integrates it forward with
  classical 4th-order Runge-Kutta (`dt = 0.01 ms` by default — needed
  because the sodium activation kinetics are fast, and a naive Euler
  integrator either needs an even smaller step or drifts/oscillates).
- `experiments/phase1_single_neuron/run.py` — a script that injects a step
  current, simulates, and plots voltage, all three gating variables, and the
  injected current, stacked on shared time axes. Conductances and current
  amplitude are CLI flags so this doubles as a tuning sandbox.
- `tests/test_hh_neuron.py` — the validation. Specifically: the neuron sits
  quietly at rest with zero input; a strong step current produces a real
  spike (`V` crossing well above 0 mV); a weak step current produces no
  spike; increasing current doesn't decrease spike count; the gating
  variables never leave `[0, 1]`; and — the check I actually care about most
  — artificially crippling `g_Na` raises the effective threshold enough that
  a previously-spiking current stimulus stops spiking, since that's a direct
  test that the sodium-driven feedback loop described above is doing what
  it's supposed to.

All 7 tests pass. Running the experiment script at 10 µA/cm² produces two
clean spikes with the expected shape — sharp upstroke, ~40 mV overshoot,
afterhyperpolarization, recovery — matching the qualitative picture from the
original paper. At 0.5 µA/cm² (subthreshold), voltage rises only a few mV
and never spikes. That threshold behavior — not a gradual transition, but a
fairly sharp on/off — is the whole point of the model, and it's the thing
I most wanted to see reproduced before calling Phase 1 done.

## What was fiddly

The rate functions `alpha_m` and `alpha_n` both have a `0/0` at one specific
voltage (the algebraic form has `x / (1 - exp(-x))`, which is well-behaved
everywhere except exactly `x = 0`, where it's a removable singularity with a
known limit). Needed to special-case that value explicitly rather than let
it silently divide by zero or NaN out — the kind of bug that stays quiet
unless a simulation happens to pass through that exact voltage, which happens
more often than you'd expect since it sits close to typical resting/threshold
values.

## Phase 2 (proposed, not yet built)

Now that a single neuron reproduces textbook behavior, the next phase is
**small networks of connected HH neurons** — the first step toward anything
that could be called a "nervous system":

1. **Synapse model** in `core/` — start with a simple conductance-based
   synapse (presynaptic spike triggers a transient conductance change in the
   postsynaptic neuron), plus a basic gap-junction (electrical, direct
   coupling) option, since *C. elegans* uses both extensively.
2. **A toy network** in `networks/` — a handful of neurons (2-5) wired by
   hand, to test that spikes actually propagate and that excitatory/
   inhibitory connections behave as expected.
3. **New experiment folder** — `experiments/phase2_small_network/` —
   testing things like: does one neuron reliably trigger another through a
   synapse? Can we build a simple feedback loop? What does synaptic delay do
   to network timing?
4. **New tests** — network-level correctness (e.g., a postsynaptic neuron
   should not spike from a single subthreshold-strength synaptic input, but
   should from a strong one).

Only after small hand-built networks behave sensibly does it make sense to
bring in real *C. elegans* connectome data (Phase 3+) — no point loading 302
real neurons' worth of wiring before trusting that 2 fake ones talk to each
other correctly.
