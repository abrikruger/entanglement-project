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

## Follow-up

A small neural network learns the Stage 1 wavefunction by lowering its energy, then gets opened up with neuron patching: [neural-wavefunction](https://github.com/abrikruger/neural-wavefunction).

## Run it

```
pip install -r requirements.txt
python double_well.py
python entangled.py
```

Each script runs on its own in under a minute, prints its results, and saves its figures next to the script. The copies in `figures/` and the printed results in `output_stage1.txt` and `output_stage2.txt` came from these runs.

`PROJECT_PLAN.md` has the full equations, results tables and reading list.
