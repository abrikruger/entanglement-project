"""
How often you look: decoherence and the quantum Zeno effect in the double well
=============================================================================

Stage 3c of the Entanglement Project. Builds on Stage 3a, "could be" vs "is".
Same well and units (hbar = 1, m = 1):  V(x) = (x^2 - b^2)^2,  b = 1.5

Idea: the natural state is undecided (a definite state with no definite side).
Being on one side is what constant contact with the surroundings produces.
Here the surroundings "check which side" at a rate gamma, and we turn that
rate up from 0 to very large.

The model
---------
Below the hill only the two lowest states matter (the next one is far higher),
so in the valley basis {L, R} the double well is a two-level system:
    H = -(dE/2) * sigma_x            (tunnelling, dE = E1 - E0 from the grid)
The surroundings checking the side is the Lindblad equation (1976):
    d rho/dt = -i [H, rho] + gamma * ( sigma_z rho sigma_z - rho )
sigma_z = +1 on the left, -1 on the right, so each "check" asks "left or right?".
The check leaves P(left), P(right) alone and shrinks the link <L|rho|R>
at rate 2*gamma.

Two runs for each looking rate gamma:
  A. Start undecided, in the ground state phi_0:  watch the link fade
  B. Start decided, on the left (L):              watch the tunnelling
Strong looking freezes B in place (quantum Zeno effect). With
Bloch vector z = P(left) - P(right), for gamma >> dE:
    dz/dt = -( dE^2 / (2 gamma) ) * z
so the time to reach P(right) = 0.25 is  t = 2 * gamma * ln 2 / dE^2.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
COLORS = ["#1b1042", "#7b3fe4", "#b27cff", "#1aa3c9", "#9a96b8"]

# ---------------------------------------------------------------
# 0. dE from the same grid as Stage 1
# ---------------------------------------------------------------
N = 600
x = np.linspace(-4, 4, N)
dx = x[1] - x[0]
b = 1.5
V = (x**2 - b**2) ** 2
D2 = (np.diag(np.full(N, -2.0)) + np.diag(np.ones(N - 1), 1)
      + np.diag(np.ones(N - 1), -1)) / dx**2
E = np.linalg.eigvalsh(-0.5 * D2 + np.diag(V))
dE = E[1] - E[0]
period = 2 * np.pi / dE
gap_next = E[2] - E[1]

# ---------------------------------------------------------------
# 1. Two-level model in the valley basis (index 0 = L, 1 = R)
# ---------------------------------------------------------------
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
H = -(dE / 2) * sx
I2 = np.eye(2)


def liouvillian(gamma):
    """Matrix acting on vec(rho) (row-major): d vec(rho)/dt = Lmat @ vec(rho)."""
    Lm = -1j * (np.kron(H, I2) - np.kron(I2, H.T))
    Lm += gamma * (np.kron(sz, sz.T) - np.kron(I2, I2))
    return Lm


def evolve(rho0, gamma, ts):
    """Exact solution rho(t) = exp(L t) rho0, through the eigenvectors of L."""
    Lm = liouvillian(gamma)
    w, Vv = np.linalg.eig(Lm)
    c = np.linalg.solve(Vv, rho0.reshape(-1))
    out = (Vv @ (np.exp(np.outer(w, ts)) * c[:, None])).T
    return out.reshape(len(ts), 2, 2)


ground = np.array([1, 1]) / np.sqrt(2)          # phi_0 = (L + R)/sqrt(2)
rho_ground = np.outer(ground, ground).astype(complex)
rho_left = np.array([[1, 0], [0, 0]], dtype=complex)

gammas = np.array([0, 0.1, 1, 10, 100]) * dE     # looks per unit time, in units of dE
labels = ["no looking", "0.1 dE", "1 dE", "10 dE", "100 dE"]
ts = np.linspace(0, 3 * period, 1500)

lines = []
p = lines.append
p("=" * 72)
p("How often you look: decoherence and the quantum Zeno effect")
p("=" * 72)
p(f"dE = {dE:.6f},  tunnelling period 2*pi/dE = {period:.1f}")
p(f"Two-level model is fair: next state is {gap_next:.3f} higher, {gap_next / dE:.0f} x dE")
p("Looking rate gamma is given in units of dE (1 dE = about one look per "
  f"{1 / dE:.0f} time units).")

# ---------------------------------------------------------------
# A. Start undecided: does it become definite?
# ---------------------------------------------------------------
p("")
p("A. Start undecided (ground state phi_0). Link |<L|rho|R>| and purity:")
p(f"{'looking rate':>14s}{'link at t=0':>13s}{'after 1 period':>16s}{'after 3':>10s}"
  f"{'purity at end':>15s}{'P(right) at end':>17s}{'energy above E0':>17s}")
resA = []
for g, lab in zip(gammas, labels):
    r = evolve(rho_ground, g, ts)
    link = np.abs(r[:, 0, 1])
    pur = np.real(np.einsum("tij,tji->t", r, r))
    pr = np.real(r[:, 1, 1])
    en = np.real(np.einsum("ij,tji->t", H, r)) - (-dE / 2)
    i1 = np.argmin(np.abs(ts - period))
    p(f"{lab:>14s}{link[0]:13.3f}{link[i1]:16.3f}{link[-1]:10.3f}{pur[-1]:15.3f}"
      f"{pr[-1]:17.3f}{en[-1] / dE:13.3f} dE")
    resA.append((link, pur))

# ---------------------------------------------------------------
# B. Start on the left: does it tunnel?
# ---------------------------------------------------------------
p("")
p("B. Start on the left (L). Tunnelling to the right:")
p(f"{'looking rate':>14s}{'most P(right) reached':>23s}{'time to P(right)=0.25':>24s}{'Zeno formula':>14s}")
resB = []
for g, lab in zip(gammas, labels):
    tl = np.linspace(0, 400 * period, 40001) if g >= 10 * dE else ts
    r = evolve(rho_left, g, tl)
    pr = np.real(r[:, 1, 1])
    hit = np.nonzero(pr >= 0.25)[0]
    t25 = tl[hit[0]] if len(hit) else np.nan
    zeno = 2 * g * np.log(2) / dE**2 if g > 0 else np.nan
    zs = f"{zeno:14.0f}" if g >= 10 * dE else f"{'-':>14s}"
    p(f"{lab:>14s}{pr.max():23.3f}{t25:20.0f}    {zs}")
    resB.append((tl, pr))

# Zeno sweep: time to reach P(right) = 0.25 against looking rate
sweep = np.logspace(-2, 3, 26) * dE
t25s = []
for g in sweep:
    tl = np.linspace(0, max(3 * period, 6 * g * np.log(2) / dE**2), 20001)
    pr = np.real(evolve(rho_left, g, tl)[:, 1, 1])
    hit = np.nonzero(pr >= 0.25)[0]
    t25s.append(tl[hit[0]] if len(hit) else np.nan)
t25s = np.array(t25s)
p("")
p(f"Time to P(right) = 0.25 only grows as looking increases: {t25s[0]:.0f} at 0.01 dE.")
p(f"At 1000 dE it takes {t25s[-1]:,.0f}, about {t25s[-1] / period:,.0f} tunnelling periods.")
p("")
p("Reading it:")
p(" - No looking: the undecided state stays undecided (link 0.5, purity 1),")
p("   and a particle started on the left tunnels back and forth forever.")
p(" - Some looking: the link fades, purity drops to 0.5 and the energy rises")
p("   by dE/2: undecided becomes 'already on one side, unknown'.")
p("   P(right) stays 0.5 the whole time; only the link changes.")
p(" - Constant looking: the particle started on the left is frozen there.")
p("   The more often you check, the slower it tunnels (quantum Zeno effect).")

text = "\n".join(lines)
print(text)
with open(os.path.join(OUT, "output_stage3c.txt"), "w", encoding="utf-8") as fh:
    fh.write(text + "\n")

# ---------------------------------------------------------------
# Figure
# ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
for (link, pur), lab, c in zip(resA, labels, COLORS):
    ax[0].plot(ts / period, link, color=c, lw=2, label=lab)
ax[0].set_xlabel("time (tunnelling periods)")
ax[0].set_ylabel("link between valleys  |<L|rho|R>|")
ax[0].set_title("A. Start undecided: looking makes it definite")
ax[0].legend(title="looking rate", fontsize=9)

for (tl, pr), lab, c, g in zip(resB, labels, COLORS, gammas):
    sel = tl <= 3 * period
    ax[1].plot(tl[sel] / period, pr[sel], color=c, lw=2, label=lab)
ax[1].set_xlabel("time (tunnelling periods)")
ax[1].set_ylabel("P(right)")
ax[1].set_title("B. Start on the left: looking stops the crossing")
ax[1].legend(title="looking rate", fontsize=9, loc="upper right")

ax[2].loglog(sweep / dE, t25s / period, "o", color="#7b3fe4", label="simulated")
gg = np.logspace(0.5, 3, 50) * dE
ax[2].loglog(gg / dE, 2 * gg * np.log(2) / dE**2 / period, "--", color="#9a96b8",
             label="Zeno formula 2 gamma ln2 / dE^2")
ax[2].set_xlabel("looking rate (units of dE)")
ax[2].set_ylabel("time to reach P(right) = 0.25 (periods)")
ax[2].set_title("The more you look, the slower it crosses")
ax[2].legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figures", "fig13_decoherence_zeno.png"), dpi=150, metadata={"Software": None})
print("\nSaved: output_stage3c.txt, fig13_decoherence_zeno.png")
