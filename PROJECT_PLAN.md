# Entanglement Project: Plan

**Owner:** Abri Kruger
**Language:** Python (NumPy and Matplotlib)
**Resume line (draft):** *Simulated quantum tunnelling and entanglement in double-well systems using numerical linear algebra in Python; trained a neural-network wavefunction and analyzed it with interpretability methods.*

---

## The core idea

A particle isn't "at" a spot. It only *could be* at each spot, and it stays undecided until something nudges it. A second question is how something can end up on the other side of a barrier without crossing it.

The model for both is a **double well**: two valleys with a hill between them.

---

## Stage 1: Double-well starter (done)

**Files:** `double_well.py`, `output.txt`, `fig1_states.png`, `fig2_tunnelling.png`, `fig3_nudge.png`, `fig4_nudged_tunnelling.png`, `tunnelling.gif`

**The equations, in full (units ħ = 1, m = 1):**

- Time-free Schrödinger equation:
  -(ħ²/2m) · d²ψ/dx² + V(x) · ψ(x) = E · ψ(x)
- Potential with a nudge:
  V(x) = a·(x² − b²)² + ε·x,  with a = 1, b = 1.5
- On the grid:
  d²ψ/dx² ≈ (ψ[i+1] − 2ψ[i] + ψ[i−1]) / dx²,  so the equation becomes H ψ = E ψ
- Time evolution:
  ψ(x, t) = Σₙ cₙ · e^(−i·Eₙ·t/ħ) · φₙ(x),  with cₙ = ⟨φₙ | ψ(x, 0)⟩

**Results:**

| Finding | Number |
|---|---|
| Barrier height | 5.06 |
| Lowest two energy steps | 1.971 and 2.012, both *below* the barrier |
| Split of each state between the two sides | exactly 50/50 |
| Tunnel splitting, ΔE | 0.0418, which gives a period of about 150 time units |
| Start on the left, P(right) after half a period | 0.998, meaning it crossed without enough energy to go over |
| Nudge of 0.1 × ΔE | 63 / 37 |
| Nudge of 1 × ΔE | 97 / 3, so it has effectively "picked" a side |
| Most that reaches the right with a 0.5 × ΔE tilt against crossing | 35% |
| Most that reaches the right with a 2 × ΔE tilt against crossing | 3.5% |

**Takeaway:** a balanced system stays undecided, and a tiny nudge decides it.

---

## Stage 2: Two entangled particles (done)

**Files:** `entangled.py`, `output_stage2.txt`, `fig5_joint_density.png`, `fig6_measurements.png`, `fig7_coupling.png`, `fig8_growth.png`, `fig9_one_sided_nudge.png`

**Method:** each particle uses the 10 lowest Stage 1 states as its basis. A two-particle state is a 10 × 10 table C, with Ψ(x_A, x_B) = Σ Cᵢⱼ φᵢ(x_A) φⱼ(x_B).

**The equations:**

- Factors when C = u ⊗ v, i.e. rank C = 1. For the L/R table: C_LL·C_RR − C_LR·C_RL = 0.
- Entanglement in bits: S = − Σ sₖ² log₂ sₖ², with sₖ the singular values of C.
- Pair that pushes apart: H = H_A ⊗ I + I ⊗ H_B + g · x_A ⊗ x_B, with J = g·b².
- Bell test (CHSH): S = |E(a,b) − E(a,b′) + E(a′,b) + E(a′,b′)|, at most 2 if sides are fixed in advance. The measurement "setting" is how long each particle tunnels before its side is checked.

**Results:**

| Finding | Number |
|---|---|
| (LR + RL)/√2: determinant of L/R table | −0.5 (won't factor) |
| Its entanglement | 1.000 bit |
| Measure A then B, 10,000 runs, B opposite | 99.7% (undecided pair: 50.2%) |
| Bell test score | 2.807 (classical limit 2, quantum limit 2.828) |
| Lowest state entanglement at J = 1 × ΔE / 2 × ΔE / 5 × ΔE | 0.51 / 0.79 / 0.96 bits |
| Start A left, B right with J = 2 × ΔE: peak entanglement | 0.977 bits at t ≈ 118, halfway through the pair swapping sides together |
| Nudge A alone by 0.1 × ΔE (J = 2 × ΔE) | P(A right) = 0.17, P(B right) = 0.82 |
| Nudge A alone by 1 × ΔE | P(A right) = 0.01, P(B right) = 0.97, entanglement 0.009 bits |

**Takeaway:** a pair that pushes apart becomes entangled on its own. Nudging one particle decides both, and it takes a smaller nudge than for a single particle, because the pair can only tunnel together, which is slower.

---

## Next project (moved out): a neural-network wavefunction with interpretability

**Goal:** let a small neural network *be* the wavefunction ψ(x). Train it to find the double well's lowest state by lowering its energy, without ever solving the matrix. Then open it up to see what it learned.

**Steps:**

1. **The network as ψ(x):** a small network takes x as input and outputs ψ(x).
2. **The energy to minimise:**
   E[ψ] = ( Σᵢ ψᵢ · (Hψ)ᵢ · dx ) / ( Σᵢ ψᵢ² · dx )
   Since the true lowest state gives the smallest possible value of E, training pushes the network towards it.
3. **Check against the exact answer:** compare the network's energy with E₀ = 1.9705 from Stage 1, and its shape with φ₀(x). Report the error and the overlap.
4. **Add the nudge:** retrain, or fine-tune, with ε ≠ 0 and confirm that the network's P(right) tips the same way as in Stage 1.
5. **Before-and-after patching:** run the trained network on the un-nudged and the nudged versions. Swap individual hidden neurons from one into the other and measure which ones move P(right). This shows which parts of the network "respond to the tilt."
6. **Interpretability questions:** Does any neuron come to mean "left valley" or "right valley"? Do the concepts overlap (superposition of features)?

**Why it matters:** this is the Carleo and Troyer (2017) idea of neural-network quantum states, combined with transformer-style interpretability tools (activation patching).

---

## Other ideas noted (not chosen yet)

- Rebuild the probability blob from simulated single-dot measurements (neural-network tomography).
- A toy-superposition network compared side by side with quantum superposition.

---

## Sources to read for the math

The papers are grouped by the stage they feed into. Where a paper sits behind a journal paywall, the arXiv link is the free full text. ★ marks the ones most worth reading first.

### For Stage 3: neural networks as wavefunctions
- ★ **Carleo & Troyer (2017).** *Solving the quantum many-body problem with artificial neural networks.* Science 355, 602. This is the original neural-network quantum state paper, and Stage 3 is based on its energy-minimisation setup. Free: [arXiv:1606.02318](https://arxiv.org/abs/1606.02318)
- ★ **Torlai et al. (2018).** *Neural-network quantum state tomography.* Nature Physics 14, 447. A network learns the state only from measurement results, the "dots build the blob" idea. Free: [arXiv:1703.05334](https://arxiv.org/abs/1703.05334)

### For Stage 3: interpretability, the before-and-after tools
- ★ **Elhage et al. (2022).** *Toy Models of Superposition.* Shows how networks overlap more concepts than they have neurons. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652)
- **Bricken et al. (2023).** *Towards Monosemanticity.* Uses sparse autoencoders to pull overlapping concepts apart. [transformer-circuits.pub](https://transformer-circuits.pub/2023/monosemantic-features)
- **Meng et al. (2022).** *Locating and Editing Factual Associations in GPT.* Introduced causal tracing, a form of activation patching. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)

### Quantum machine learning: gradients without peeking inside
- ★ **Schuld et al. (2019).** *Evaluating analytic gradients on quantum hardware.* The parameter-shift rule. [arXiv:1811.11184](https://arxiv.org/abs/1811.11184)
- **Mitarai et al. (2018).** *Quantum circuit learning.* [arXiv:1803.00745](https://arxiv.org/abs/1803.00745)
- **McClean et al. (2018).** *Barren plateaus in quantum neural network training landscapes.* [arXiv:1803.11173](https://arxiv.org/abs/1803.11173)
- **Kingma & Welling (2013).** *Auto-Encoding Variational Bayes.* The reparameterisation trick. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
- **Grover (1996).** *A fast quantum mechanical algorithm for database search.* Uses interference to "nudge" towards the right answer. [arXiv:quant-ph/9605043](https://arxiv.org/abs/quant-ph/9605043)
- **Ringbauer et al. (2022).** *A universal qudit quantum processor with trapped ions.* Nature Physics. The Innsbruck qudit computer. [arXiv:2109.06903](https://arxiv.org/abs/2109.06903)

### For Stage 2: entanglement and Bell tests
- ★ **Bell (1964).** *On the Einstein Podolsky Rosen paradox.* Physics 1, 195. Short, and the math is readable. [DOI](https://doi.org/10.1103/PhysicsPhysiqueFizika.1.195)
- **Aspect, Dalibard & Roger (1982).** Physical Review Letters 49, 1804. The landmark Bell-test experiment. [DOI](https://doi.org/10.1103/PhysRevLett.49.1804)
- **Hensen et al. (2015).** *Loophole-free Bell inequality violation.* [arXiv:1508.05949](https://arxiv.org/abs/1508.05949)
- **Yin et al. (2017).** *Satellite-based entanglement distribution over 1200 km* (Micius). [arXiv:1707.01339](https://arxiv.org/abs/1707.01339)

### Time, and "crossing without crossing"
- ★ **Page & Wootters (1983).** *Evolution without evolution.* Physical Review D 27, 2885. Time emerging from entanglement. [DOI](https://doi.org/10.1103/PhysRevD.27.2885)
- **Aharonov & Vaidman (2001).** *The two-state vector formalism: an updated review.* [arXiv:quant-ph/0105101](https://arxiv.org/abs/quant-ph/0105101)
- **Feynman (1948).** *Space-time approach to non-relativistic quantum mechanics.* Reviews of Modern Physics 20, 367. The "every possible path" idea. [DOI](https://doi.org/10.1103/RevModPhys.20.367)
- **DeWitt (1967).** *Quantum theory of gravity. I.* Physical Review 160, 1113. The Wheeler–DeWitt equation. [DOI](https://doi.org/10.1103/PhysRev.160.1113)
- **Maldacena & Susskind (2013).** *Cool horizons for entangled black holes* (ER = EPR). [arXiv:1306.0533](https://arxiv.org/abs/1306.0533)
- **Rovelli (1996).** *Relational quantum mechanics.* [arXiv:quant-ph/9609002](https://arxiv.org/abs/quant-ph/9609002)

### Background experiments and ideas
- **Fein et al. (2019).** *Quantum superposition of molecules beyond 25 kDa.* Nature Physics 15, 1242. The 2,000-atom double-slit experiment. [DOI](https://doi.org/10.1038/s41567-019-0663-9)
- **Hopfield (1982).** *Neural networks and physical systems with emergent collective computational abilities.* PNAS 79, 2554. [DOI](https://doi.org/10.1073/pnas.79.8.2554)
- **Hameroff & Penrose (2014).** *Consciousness in the universe.* Physics of Life Reviews 11, 39. [DOI](https://doi.org/10.1016/j.plrev.2013.08.002)
- **Born (1926).** The probability rule. Zeitschrift für Physik 37, 863. [DOI](https://doi.org/10.1007/BF01397477)

### Textbook for the Stage 1 math
- **Griffiths & Schroeter,** *Introduction to Quantum Mechanics* (3rd ed.). Chapter 2 covers the time-free Schrödinger equation and wells, and Chapter 3 covers the linear-algebra view.

