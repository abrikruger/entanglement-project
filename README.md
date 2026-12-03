# Entanglement Project

A particle that isn't on either side, only *could be*, until something nudges it. This project simulates that in Python with NumPy, using a double well: two valleys with a hill between them.

**Project page:** https://abrikruger.github.io/entanglement-project/

![Probability cloud tunnelling through the barrier](figures/tunnelling.gif)

## Stage 1: double well and tunnelling (`double_well.py`)

The Schrödinger equation on a grid becomes a matrix problem, H ψ = E ψ. Its eigenvectors are the allowed states.

| Finding | Number |
|---|---|
| Lowest two energies, both below the hill (5.06) | 1.971 and 2.012 |
| Split of each state between the two sides | 50 / 50 |
| Start on the left, chance on the right after half a period | 99.8% |
| Split after a nudge equal to the tunnel splitting ΔE = 0.0418 | 97 / 3 |
| Most that crosses when tilted against it by 2 × ΔE | 3.5% |

## Stage 2: two entangled particles (`entangled.py`)

Each particle gets its own double well, and the tensor product gives four joint options: LL, LR, RL, RR.

| Finding | Number |
|---|---|
| Entanglement of (LR + RL)/√2; its table has determinant −0.5, so it won't factor | 1.00 bit |
| Measure A then B, 10,000 runs: B on the opposite side | 99.7% |
| Bell test (CHSH) score; anything decided in advance stays at or below 2 | 2.81 |
| Entanglement of the lowest state when the particles push apart (J = 2 × ΔE) | 0.79 bit |
| Chance A is on the right after nudging only A by 0.1 × ΔE (one particle alone: 37%) | 17% |

The coupled pair is more sensitive to a nudge than a single particle: it can only swap sides as a pair, which is much slower, so a smaller tilt stops it.

## Stage 3: "could be" vs "is", and backwards probability

**3a (`could_vs_is.py`).** "50/50" can mean *already on one side, we don't know which* (a mixture) or *not on a side until measured* (the superposition φ₀). Density matrices hold both.

| Finding | Superposition | Mixture |
|---|---|---|
| P(right) | 0.500 | 0.500 |
| Chance of measuring E₀ | 1.000 | 0.500 |
| Interference dips in momentum | 4 | 0 |
| Purity Tr(ρ²) | 1.000 | 0.500 |
| Link between valleys ⟨L\|ρ\|R⟩ | 0.500 | 0.000 |

Measuring the side wipes the link (0.500 → 0.002): the superposition becomes the mixture.

**3b (`backwards_probability.py`).** The two-state vector formalism uses the start *and* the end.

| Finding | Number |
|---|---|
| Start φ₀, found on the right half a period later: chance it was on the right at the start (ABL rule; start alone says 0.5) | 0.000 |
| Firm check in the middle, start leaning right, end leaning left | 0.717 |
| Weak value of "on the right" for the same start and end | 2.690 |
| Average of 100,000 simulated gentle readings | 2.59 ± 0.02 |

**3c (`decoherence_zeno.py`).** The surroundings check "left or right?" at a rate γ (Lindblad equation, two-state model of L and R).

| Finding | Number |
|---|---|
| Link ⟨L\|ρ\|R⟩ of the undecided state with no looking, forever | 0.500 |
| Same, after 3 periods with γ = 0.1 ΔE (purity → 0.5, P(right) stays 0.5) | 0.012 |
| Time to reach P(right) = 0.25 from the left: no looking → γ = 100 ΔE | 25 → 3,316 |
| Zeno formula 2γ ln 2 / ΔE² at γ = 100 ΔE | 3,315 |

**3d (`three_state.py`).** Three states, left / right / one "undecided", as a rate model, against the quantum model where undecided states carry a phase.

| Finding | Quantum | A, B, C |
|---|---|---|
| Most P(right) with nobody looking, started left | 1.000 | 0.500 |
| Time to P(right) = 0.25 at looking rate 1000 ΔE | 33,150 | 17 (same at every rate) |
| Undecided states with θ = 0, π/2, π: energy above E₀ | 0, ½, 1 ΔE | one state only |

## Follow-up

A small neural network learns the Stage 1 wavefunction by lowering its energy, then gets opened up with neuron patching: [neural-wavefunction](https://github.com/abrikruger/neural-wavefunction).

## Run it

```
pip install -r requirements.txt
python double_well.py
python entangled.py
python could_vs_is.py
python backwards_probability.py
python decoherence_zeno.py
python three_state.py
```

Each script runs on its own in under a minute, prints its results, and saves its figures next to the script. The Stage 3 scripts save their figures straight into `figures/`. The figures and the printed results in `output_stage1.txt`, `output_stage2.txt`, `output_stage3a.txt`, `output_stage3b.txt`, `output_stage3c.txt` and `output_stage3d.txt` came from these runs.

`PROJECT_PLAN.md` has the full equations, results tables and reading list.
