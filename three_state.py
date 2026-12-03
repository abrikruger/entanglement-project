"""
One "undecided" state, or a whole circle of them? An A, B, C model vs quantum
============================================================================

Stage 3d of the Entanglement Project. Builds on Stage 3c, "how often you look".
Same well and units (hbar = 1, m = 1):  V(x) = (x^2 - b^2)^2,  b = 1.5

The idea to test: three states, A = left, B = right, C = undecided.
Undecided is the natural state; looking turns it into left or right.

The A, B, C model (a rate model, every step is an ordinary chance):
    left  -> undecided   at rate kappa     (it "un-decides" on its own)
    right -> undecided   at rate kappa
    undecided -> left    at rate gamma/2   (looking decides it)
    undecided -> right   at rate gamma/2
    looking at an undecided one finds left or right, 50/50
So  P_seen(right) = P(right) + P(undecided) / 2.
kappa is set to dE, the quantum tunnelling scale, so both models have the
same speed scale. (Part B shows the result holds for any kappa.)

The quantum model is Stage 3c: two states L and R, with every undecided state
a mix (L + e^{i theta} R)/sqrt(2) that also carries a phase theta.

Three tests:
  A. Start on the left, nobody looking. Does it swing all the way across?
  B. Look more and more often. Does crossing slow down (Zeno)?
  C. Three undecided states with the same 50/50 but different phase.
     Do they look different? (momentum fringes, energy)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
VIOLET, CYAN, GREY, NAVY = "#7b3fe4", "#1aa3c9", "#9a96b8", "#1b1042"

# ---------------------------------------------------------------
# 0. The well and its two lowest states
# ---------------------------------------------------------------
N = 600
x = np.linspace(-4, 4, N)
dx = x[1] - x[0]
b = 1.5
V = (x**2 - b**2) ** 2
D2 = (np.diag(np.full(N, -2.0)) + np.diag(np.ones(N - 1), 1)
      + np.diag(np.ones(N - 1), -1)) / dx**2
Hgrid = -0.5 * D2 + np.diag(V)
E, phi = np.linalg.eigh(Hgrid)
phi0, phi1 = phi[:, 0].copy(), phi[:, 1].copy()
if phi0.sum() < 0:
    phi0 = -phi0
if phi1[x > 0].sum() < 0:
    phi1 = -phi1
dE = E[1] - E[0]
period = 2 * np.pi / dE
Lg = (phi0 - phi1) / np.sqrt(2)
Rg = (phi0 + phi1) / np.sqrt(2)

# ---------------------------------------------------------------
# 1. Quantum model (Stage 3c): Lindblad in the {L, R} basis
# ---------------------------------------------------------------
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
Hq = -(dE / 2) * sx
I2 = np.eye(2)


def quantum_p_right(gamma, ts):
    Lm = -1j * (np.kron(Hq, I2) - np.kron(I2, Hq.T)) + gamma * (np.kron(sz, sz.T) - np.eye(4))
    w, Vv = np.linalg.eig(Lm)
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex).reshape(-1)
    c = np.linalg.solve(Vv, rho0)
    r = (Vv @ (np.exp(np.outer(w, ts)) * c[:, None])).T.reshape(len(ts), 2, 2)
    return np.real(r[:, 1, 1])


# ---------------------------------------------------------------
# 2. A, B, C model: states [left, right, undecided]
# ---------------------------------------------------------------
def abc_p_right(gamma, kappa, ts):
    """dP/dt = M P, solved exactly; returns P_seen(right) = P_R + P_U/2."""
    M = np.array([[-kappa, 0, gamma / 2],
                  [0, -kappa, gamma / 2],
                  [kappa, kappa, -gamma]], dtype=float)
    w, Vv = np.linalg.eig(M)
    c = np.linalg.solve(Vv, np.array([1.0, 0, 0]))
    P = np.real(Vv @ (np.exp(np.outer(w, ts)) * c[:, None])).T
    return P[:, 1] + P[:, 2] / 2


def time_to(pr, ts, level=0.25):
    hit = np.nonzero(pr >= level)[0]
    return ts[hit[0]] if len(hit) else np.nan


kappa = dE
lines = []
p = lines.append
p("=" * 72)
p("One 'undecided' state (A, B, C model) vs quantum (a circle of them)")
p("=" * 72)
p(f"dE = {dE:.6f},  tunnelling period = {period:.1f},  A,B,C un-deciding rate kappa = dE")

# A. No looking, start on the left
ts = np.linspace(0, 3 * period, 3001)
q0 = quantum_p_right(0.0, ts)
c0 = abc_p_right(0.0, kappa, ts)
p("")
p("A. Start on the left, nobody looking. Chance it is seen on the right:")
p(f"{'time (periods)':>16s}{'quantum':>10s}{'A, B, C':>10s}")
for f in [0, 0.25, 0.5, 1.0, 1.5, 3.0]:
    i = int(round(f * period / (ts[1] - ts[0])))
    i = min(i, len(ts) - 1)
    p(f"{f:16.2f}{abs(q0[i]):10.3f}{abs(c0[i]):10.3f}")
p(f"most reached:   quantum {q0.max():.3f},  A, B, C {c0.max():.3f}")
p("Quantum swings all the way across and back. A, B, C can only drift to 0.5:")
p("a chain of ordinary chances can't overshoot and come back.")

# B. Zeno sweep
p("")
p("B. Look more often. Time for a particle started on the left to reach P(right) = 0.25:")
p(f"{'looking rate':>14s}{'quantum':>12s}{'A, B, C':>12s}")
sweep = np.array([0.01, 0.1, 1, 10, 100, 1000]) * dE
qT, cT = [], []
for g in sweep:
    tl = np.linspace(0, max(4 * period, 6 * g * np.log(2) / dE**2), 40001)
    qT.append(time_to(quantum_p_right(g, tl), tl))
    cT.append(time_to(abc_p_right(g, kappa, tl), tl))
    p(f"{g / dE:11.2f} dE{qT[-1]:12.0f}{cT[-1]:12.0f}")
p("Quantum: the more you look, the slower it crosses (Zeno).")
p("A, B, C: looking only acts on 'undecided', so it can never stop")
p("left -> undecided. Crossing never slows, whatever kappa is:")
for k in [0.1, 1, 10]:
    tk = np.linspace(0, 20 / (k * dE), 40001)
    t_lo = time_to(abc_p_right(0.01 * dE, k * dE, tk), tk)
    t_hi = time_to(abc_p_right(1000 * dE, k * dE, tk), tk)
    p(f"   kappa = {k:4} dE:  time at 0.01 dE looking = {t_lo:7.0f},  at 1000 dE = {t_hi:7.0f}")

# C. Same 50/50, different phase
p("")
p("C. Three undecided states, all 50/50: (L + e^{i theta} R) / sqrt(2)")
k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(8192, d=dx))
mom = {}
p(f"{'theta':>10s}{'P(right)':>10s}{'energy above E0':>18s}{'momentum peak at k':>20s}{'P(k = 0)':>10s}")
for th, name in [(0, "0"), (np.pi / 2, "pi/2"), (np.pi, "pi")]:
    psi = (Lg + np.exp(1j * th) * Rg) / np.sqrt(2)
    pr = np.sum(np.abs(psi[x > 0]) ** 2)
    en = abs(np.real(np.vdot(psi, Hgrid @ psi)) - E[0])
    pk = np.abs(np.fft.fftshift(np.fft.fft(psi, 8192))) ** 2
    pk /= pk.sum() * (k[1] - k[0])
    sel = np.abs(k) < 4
    kpk = abs(k[sel][np.argmax(pk[sel])])
    p0 = pk[np.argmin(np.abs(k))]
    mom[name] = pk
    p(f"{name:>10s}{pr:10.3f}{en / dE:14.3f} dE{kpk:18.2f}{p0:12.3f}")
p("Same 50/50 every time, but different fringes and different energy.")
p("One 'undecided' state C can only give one pattern. To match, C needs a")
p("phase: a whole circle of undecided states (the equator of the Bloch sphere).")

p("")
p("Reading it:")
p(" - Where they agree: both say 50/50 when you look at an undecided one,")
p("   and both turn undecided into decided when something keeps looking.")
p(" - Where they split: swinging across (A), Zeno freezing (B) and fringes (C).")
p("   All three need the undecided state to carry a phase.")
p(" - So the idea survives with one change: 'undecided' is not one state")
p("   but a family, labelled by how the two sides line up.")

text = "\n".join(lines)
print(text)
with open(os.path.join(OUT, "output_stage3d.txt"), "w", encoding="utf-8") as fh:
    fh.write(text + "\n")

# ---------------------------------------------------------------
# Figure
# ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ax[0].plot(ts / period, q0, color=VIOLET, lw=2.2, label="quantum")
ax[0].plot(ts / period, c0, color=CYAN, lw=2.2, ls="--", label="A, B, C model")
ax[0].set_xlabel("time (tunnelling periods)")
ax[0].set_ylabel("chance seen on the right")
ax[0].set_title("A. Nobody looking: only quantum swings across")
ax[0].legend()

ax[1].loglog(sweep / dE, np.array(qT) / period, "o-", color=VIOLET, lw=2, label="quantum (Zeno)")
ax[1].loglog(sweep / dE, np.array(cT) / period, "s--", color=CYAN, lw=2, label="A, B, C model")
ax[1].set_xlabel("looking rate (units of dE)")
ax[1].set_ylabel("time to reach P(right) = 0.25 (periods)")
ax[1].set_title("B. More looking: only quantum freezes")
ax[1].legend()

for name, c, ls in [("0", VIOLET, "-"), ("pi/2", NAVY, "-."), ("pi", CYAN, "--")]:
    ax[2].plot(k, mom[name], color=c, lw=2, ls=ls, label=f"theta = {name}")
ax[2].set_xlim(-5, 5)
ax[2].set_xlabel("momentum k")
ax[2].set_ylabel("chance of this momentum")
ax[2].set_title("C. Same 50/50, three different patterns")
ax[2].legend(title="(L + e^{i theta} R)/sqrt(2)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figures", "fig14_three_state.png"), dpi=150, metadata={"Software": None})
print("\nSaved: output_stage3d.txt, fig14_three_state.png")
