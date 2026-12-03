"""
"Could be" vs "is": a mixture against a superposition in the double well
=======================================================================

Stage 3a of the Entanglement Project.
Same well and units (hbar = 1, m = 1):
    V(x) = a * (x^2 - b^2)^2,   a = 1, b = 1.5,   no nudge

Two ways to say "the particle is 50/50 between the valleys":

  IS in both at once (superposition, one wavefunction)
      psi = phi_0 = (L + R) / sqrt(2)
      density matrix  rho_is = |phi_0><phi_0|

  COULD be in either (mixture, it is really in one, we don't know which)
      rho_could = 1/2 |L><L| + 1/2 |R><R|

L and R are the left-valley and right-valley states, (phi_0 +- phi_1)/sqrt(2).

A density matrix rho holds both cases. Its diagonal gives where the particle
is found. Its off-diagonal part (the "coherence" between L and R) is the only
thing that differs. So the script asks: which measurements can see it?

  1. Position     -> should look the same (diagonal only)
  2. Energy       -> "is" always gives E0; "could" gives E0 or E1, 50/50
  3. Momentum     -> "is" shows interference fringes; "could" does not
  4. Purity       -> Tr(rho^2) = 1 for "is", 1/2 for "could"
  5. Measuring the side turns "is" into (almost) "could": the coherence is lost
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
VIOLET, CYAN, GREY = "#7b3fe4", "#1aa3c9", "#9a96b8"

# ---------------------------------------------------------------
# 0. The well and its two lowest states
# ---------------------------------------------------------------
N = 600
x = np.linspace(-4, 4, N)
dx = x[1] - x[0]
a, b = 1.0, 1.5
V = a * (x**2 - b**2) ** 2
D2 = (np.diag(np.full(N, -2.0)) + np.diag(np.ones(N - 1), 1)
      + np.diag(np.ones(N - 1), -1)) / dx**2
H = -0.5 * D2 + np.diag(V)
E, phi = np.linalg.eigh(H)
phi0, phi1 = phi[:, 0], phi[:, 1]
if phi0.sum() < 0:
    phi0 = -phi0
if phi1[x > 0].sum() < 0:          # make phi_1 positive on the right
    phi1 = -phi1
E0, E1 = E[0], E[1]
dE = E1 - E0

L = (phi0 - phi1) / np.sqrt(2)     # sits in the left valley
R = (phi0 + phi1) / np.sqrt(2)     # sits in the right valley
right = x > 0
left = ~right

# ---------------------------------------------------------------
# 1. The two density matrices
# ---------------------------------------------------------------
rho_is = np.outer(phi0, phi0)
rho_could = 0.5 * np.outer(L, L) + 0.5 * np.outer(R, R)


def p_right(rho):
    return np.trace(rho[np.ix_(right, right)])


def energy_probs(rho, n=4):
    """Chance of measuring each of the lowest n energies: <phi_n| rho |phi_n>."""
    return np.array([phi[:, k] @ rho @ phi[:, k] for k in range(n)])


def mean_energy(rho):
    return np.trace(H @ rho)


def purity(rho):
    return np.trace(rho @ rho)


def coherence_LR(rho):
    """Off-diagonal element <L| rho |R>: the 'both at once' part."""
    return L @ rho @ R


def momentum_density(rho, pad=8192):
    """P(k) = <k| rho |k>, using a padded FFT for fine k resolution."""
    w, U = np.linalg.eigh(rho)                    # rho = sum_j w_j |u_j><u_j|
    k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(pad, d=dx))
    Pk = np.zeros(pad)
    for wj, u in zip(w, U.T):
        if wj > 1e-12:
            uk = np.fft.fftshift(np.fft.fft(u, pad))
            Pk += wj * np.abs(uk) ** 2
    Pk /= Pk.sum() * (k[1] - k[0])
    return k, Pk


def fringe_dips(k, Pk, kmax=5.0):
    """Count interference dips: local minima with |k| < kmax that fall below
    5% of the peak. A smooth bump (no interference) has none."""
    sel = np.abs(k) < kmax
    kk, P = k[sel], Pk[sel]
    is_min = (P[1:-1] < P[:-2]) & (P[1:-1] < P[2:]) & (P[1:-1] < 0.05 * P.max())
    return int(is_min.sum())


# Measuring the side (left or right) without reading the answer:
# rho -> P_L rho P_L + P_R rho P_R    (cuts every link between the two sides)
PL = np.diag(left.astype(float))
PR = np.diag(right.astype(float))
rho_measured = PL @ rho_is @ PL + PR @ rho_is @ PR

# ---------------------------------------------------------------
# 2. Print the comparison
# ---------------------------------------------------------------
lines = []
p = lines.append
p("=" * 66)
p("'Could be in either' (mixture) vs 'is in both at once' (superposition)")
p("=" * 66)
p(f"Well: V(x) = (x^2 - {b}^2)^2, no nudge.  E0 = {E0:.6f},  E1 = {E1:.6f},  dE = {dE:.6f}")
p("")
p(f"{'':28s}{'IS (superposition)':>20s}{'COULD (mixture)':>18s}")
p(f"{'1. P(right)':28s}{p_right(rho_is):>20.3f}{p_right(rho_could):>18.3f}")
dens_diff = np.abs(np.diag(rho_is) - np.diag(rho_could)).sum()
p(f"{'   position shapes differ by':28s}{dens_diff:>20.4f}{'(out of 2)':>18s}")
pe_is, pe_c = energy_probs(rho_is), energy_probs(rho_could)
p(f"{'2. chance of E0':28s}{pe_is[0]:>20.3f}{pe_c[0]:>18.3f}")
p(f"{'   chance of E1':28s}{pe_is[1]:>20.3f}{pe_c[1]:>18.3f}")
p(f"{'   average energy':28s}{mean_energy(rho_is):>20.6f}{mean_energy(rho_could):>18.6f}")
p(f"{'   above E0, in units of dE':28s}{(mean_energy(rho_is)-E0)/dE:>20.3f}{(mean_energy(rho_could)-E0)/dE:>18.3f}")
k, Pk_is = momentum_density(rho_is)
_, Pk_could = momentum_density(rho_could)
p(f"{'3. momentum fringes (dips)':28s}{fringe_dips(k, Pk_is):>20d}{fringe_dips(k, Pk_could):>18d}")
p(f"{'4. purity Tr(rho^2)':28s}{purity(rho_is):>20.3f}{purity(rho_could):>18.3f}")
p(f"{'   coherence <L|rho|R>':28s}{coherence_LR(rho_is):>20.3f}{coherence_LR(rho_could):>18.3f}")
p("")
p("5. Measure the side of the IS state, without reading the answer")
p(f"   P(right) after:        {p_right(rho_measured):.3f}")
p(f"   coherence after:       {coherence_LR(rho_measured):+.3f}   (was {coherence_LR(rho_is):+.3f})")
p(f"   purity after:          {purity(rho_measured):.3f}")
pe_m = energy_probs(rho_measured)
p(f"   chance of E0 / E1:     {pe_m[0]:.3f} / {pe_m[1]:.3f}")
p(f"   average energy above E0: {(mean_energy(rho_measured)-E0):.3f}  "
  f"(= {(mean_energy(rho_measured)-E0)/dE:.0f} x dE; the sharp cut at x = 0 costs extra)")
p("")
p("Reading it:")
p(" - Position alone can't tell them apart: both are 50/50.")
p(" - Energy and momentum can. Only the superposition has the L-R coherence,")
p("   and that coherence is what makes the fringes and the single sharp energy.")
p(" - Measuring the side destroys the coherence. Before: IS. After: COULD.")

text = "\n".join(lines)
print(text)
with open(os.path.join(OUT, "output_stage3a.txt"), "w", encoding="utf-8") as fh:
    fh.write(text + "\n")

# ---------------------------------------------------------------
# 3. Figures
# ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].plot(x, np.diag(rho_is) / dx, color=VIOLET, lw=2, label="IS (superposition)")
ax[0].plot(x, np.diag(rho_could) / dx, color=CYAN, lw=2, ls="--", label="COULD (mixture)")
ax0b = ax[0].twinx()
ax0b.plot(x, V, color=GREY, lw=1)
ax0b.set_ylim(0, 12)
ax0b.set_yticks([])
ax[0].set_xlabel("position x")
ax[0].set_ylabel("chance of finding it here")
ax[0].set_title("1. Position: almost the same")
ax[0].legend(loc="upper center", fontsize=9)

ax[1].plot(k, Pk_is, color=VIOLET, lw=2, label="IS: fringes")
ax[1].plot(k, Pk_could, color=CYAN, lw=2, ls="--", label="COULD: no fringes")
ax[1].set_xlim(-6, 6)
ax[1].set_xlabel("momentum k")
ax[1].set_ylabel("chance of this momentum")
ax[1].set_title("3. Momentum: only IS interferes")
ax[1].legend(fontsize=9)

idx = np.arange(2)
ax[2].bar(idx - 0.18, pe_is[:2], 0.36, color=VIOLET, label="IS")
ax[2].bar(idx + 0.18, pe_c[:2], 0.36, color=CYAN, label="COULD")
ax[2].set_xticks(idx, ["E0", "E1 (= E0 + dE)"])
ax[2].set_ylim(0, 1.1)
ax[2].set_ylabel("chance of measuring this energy")
ax[2].set_title("2. Energy: IS is one sharp value")
ax[2].legend(fontsize=9)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "figures", "fig10_could_vs_is.png"), dpi=150, metadata={"Software": None})

# Density matrices as pictures: the off-diagonal blocks are the difference
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
lim = np.abs(rho_is).max()
for a_, r, t in zip(ax, [rho_is, rho_could, rho_measured],
                    ["IS: rho = |phi0><phi0|", "COULD: 1/2|L><L| + 1/2|R><R|",
                     "IS, after measuring the side"]):
    im = a_.imshow(r, extent=[x[0], x[-1], x[-1], x[0]], cmap="PuOr", vmin=-lim, vmax=lim)
    a_.set_title(t, fontsize=11)
    a_.set_xlabel("x'")
    a_.set_ylabel("x")
fig.colorbar(im, ax=ax, shrink=0.8, label="rho(x, x')")
fig.savefig(os.path.join(OUT, "figures", "fig11_density_matrices.png"), dpi=150, bbox_inches="tight", metadata={"Software": None})
print("\nSaved: output_stage3a.txt, fig10_could_vs_is.png, fig11_density_matrices.png")
