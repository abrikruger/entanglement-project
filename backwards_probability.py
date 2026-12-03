"""
Backwards probability in the double well: the two-state vector formalism
========================================================================

Stage 3b of the Entanglement Project. Builds on Stage 3a, "could be vs is".
Same well and units (hbar = 1, m = 1):  V(x) = (x^2 - b^2)^2,  b = 1.5

The usual maths only runs forward: start state -> evolve -> predict.
Aharonov, Bergmann & Lebowitz (1964) also used the END result. Between a
start (pre-selection) and an end (post-selection) the particle is described
by two states at once:
    forward state   |psi_i(t)>  = U(t)     |psi_i>      (from the start)
    backward state  <psi_f(t)|  = <psi_f| U(T - t)      (from the end)

Part A  The glass (strong check in the middle, ABL rule)
    Start: "could be left or right" = ground state phi_0 (50/50).
    End:   at time T you grab right and the particle is there (state R).
    Question: if you had checked the side at time t in between, what is
    the chance it was on the right?
        forward only:  P(right at t) = 0.5 for every t (phi_0 never changes)
        ABL rule:      P(right at t | start, end) =
            |<psi_f| U(T-t) P_R U(t) |psi_i>|^2
            -------------------------------------------------------------
            |<psi_f| U(T-t) P_R U(t) |psi_i>|^2 + |<psi_f| U(T-t) P_L U(t) |psi_i>|^2

Part B  The gentle peek (weak measurement, weak value)
    Weak value of "on the right":
        (P_R)_w = <psi_f| P_R |psi_i> / <psi_f| psi_i>
    It is not limited to 0..1. With a start and end that are nearly
    opposite, the gentle peek reads MORE than 100% on the right.
    We simulate a real pointer: a Gaussian needle of width sigma, shifted
    by g = 1 if the particle is on the right. Small sigma = strong check,
    large sigma = gentle peek. We keep only runs that end in psi_f and
    average the needle reading.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
VIOLET, CYAN, GREY = "#7b3fe4", "#1aa3c9", "#9a96b8"
rng = np.random.default_rng(0)

# ---------------------------------------------------------------
# 0. The well, its states, and time evolution
# ---------------------------------------------------------------
N = 600
x = np.linspace(-4, 4, N)
dx = x[1] - x[0]
b = 1.5
V = (x**2 - b**2) ** 2
D2 = (np.diag(np.full(N, -2.0)) + np.diag(np.ones(N - 1), 1)
      + np.diag(np.ones(N - 1), -1)) / dx**2
H = -0.5 * D2 + np.diag(V)
E, phi = np.linalg.eigh(H)
phi0, phi1 = phi[:, 0].copy(), phi[:, 1].copy()
if phi0.sum() < 0:
    phi0 = -phi0
if phi1[x > 0].sum() < 0:
    phi1 = -phi1
dE = E[1] - E[0]
period = 2 * np.pi / dE                     # full left -> right -> left tunnelling time
L = (phi0 - phi1) / np.sqrt(2)
R = (phi0 + phi1) / np.sqrt(2)
right = (x > 0).astype(float)
left = 1 - right


def U(psi, t):
    """exp(-i H t) psi, using all eigenstates."""
    c = phi.T @ psi
    return phi @ (np.exp(-1j * E * t) * c)


def U_back(psi, t):
    """<psi| U(t), returned as a ket: U(t)^dagger psi = exp(+i H t) psi."""
    c = phi.T @ psi
    return phi @ (np.exp(+1j * E * t) * c)


lines = []
p = lines.append

# ---------------------------------------------------------------
# Part A: the glass. Start phi_0, end R at time T, check the side at t
# ---------------------------------------------------------------
T = period / 2
ts = np.linspace(0, T, 201)
abl, forward, weakA = [], [], []
for t in ts:
    fwd = U(phi0.astype(complex), t)                 # forward state at t
    bwd = U_back(R.astype(complex), T - t)           # backward state at t
    aR = np.vdot(bwd, right * fwd)                   # <f|U(T-t) P_R U(t)|i>
    aL = np.vdot(bwd, left * fwd)
    abl.append(abs(aR) ** 2 / (abs(aR) ** 2 + abs(aL) ** 2))
    forward.append(np.sum(right * abs(fwd) ** 2))
    weakA.append((aR / (aR + aL)).real)
abl, forward, weakA = map(np.array, (abl, forward, weakA))

p("=" * 70)
p("PART A: the glass. Start 'could be either' (phi_0), end 'grabbed right' (R)")
p("=" * 70)
p(f"dE = {dE:.6f},  tunnelling period = 2*pi/dE = {period:.1f},  end time T = period/2 = {T:.1f}")
p("Chance it was on the right if checked at time t:")
p(f"{'t':>8s}{'t / T':>8s}{'forward only':>15s}{'ABL (start+end)':>18s}{'weak value':>13s}")
for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
    i = int(round(frac * (len(ts) - 1)))
    p(f"{ts[i]:8.1f}{frac:8.2f}{forward[i]:15.3f}{abl[i]:18.3f}{weakA[i]:13.3f}")
p("Forward only stays at 0.5. Knowing the end changes what you can say about")
p("the middle: right at the end, left half a tunnelling period before.")

# ---------------------------------------------------------------
# Part B: the gentle peek. Weak value above 1
# ---------------------------------------------------------------
alpha = np.deg2rad(50)
psi_i = np.cos(alpha) * L + np.sin(alpha) * R                 # start: leaning right
psi_f = -0.6 * L + 0.8 * R                                    # end: nearly opposite on the left
psi_f /= np.linalg.norm(psi_f)

aR = psi_f @ (right * psi_i)
aL = psi_f @ (left * psi_i)
weakR, weakL = aR / (aR + aL), aL / (aR + aL)
ablR = aR**2 / (aR**2 + aL**2)
p("")
p("=" * 70)
p("PART B: the gentle peek. Weak value of 'on the right'")
p("=" * 70)
p(f"start  psi_i = cos(50 deg) L + sin(50 deg) R = {np.cos(alpha):.3f} L + {np.sin(alpha):.3f} R")
p(f"end    psi_f = -0.6 L + 0.8 R")
p(f"<f|P_R|i> = {aR:+.3f}   <f|P_L|i> = {aL:+.3f}   <f|i> = {aR + aL:+.3f}")
p(f"weak value on the right (P_R)_w = {aR:+.3f} / {aR + aL:+.3f} = {weakR:+.3f}")
p(f"weak value on the left  (P_L)_w = {aL:+.3f} / {aR + aL:+.3f} = {weakL:+.3f}")
p(f"they still add to 1: {weakR + weakL:+.3f}")
p(f"strong check (ABL) for the same start and end: P(right) = {ablR:.3f}")

# Simulate the pointer: needle q starts as a Gaussian of width sigma at 0,
# and moves by g = 1 if the particle is on the right. Keep only runs ending in psi_f.
q = np.linspace(-60, 60, 24001)
dq = q[1] - q[0]
sigmas = np.array([0.1, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 12])
mean_read = []
for s in sigmas:
    g0 = np.exp(-q**2 / (4 * s**2))                    # needle if on the left
    g1 = np.exp(-(q - 1) ** 2 / (4 * s**2))            # needle if on the right
    needle = aL * g0 + aR * g1                         # needle in the kept runs
    w = needle**2
    mean_read.append((q * w).sum() / w.sum())
mean_read = np.array(mean_read)

# Monte Carlo at one gentle setting: individual readings vs their average
s = 5.0
g0 = np.exp(-q**2 / (4 * s**2))
g1 = np.exp(-(q - 1) ** 2 / (4 * s**2))
w = (aL * g0 + aR * g1) ** 2
w /= w.sum()
reads = rng.choice(q, size=100_000, p=w)
p("")
p("Simulated needle (g = 1 means 'on the right'), kept runs only:")
p(f"{'needle width sigma':>20s}{'average reading':>18s}   strength")
for s_, m in zip(sigmas, mean_read):
    tag = "strong" if s_ < 0.5 else ("gentle" if s_ >= 3 else "in between")
    p(f"{s_:20.2f}{m:18.3f}   {tag}")
p(f"Gentle peek, sigma = 5, 100,000 kept runs:")
p(f"  single readings spread from {np.percentile(reads, 2.5):+.1f} to {np.percentile(reads, 97.5):+.1f} (middle 95%)")
p(f"  average reading = {reads.mean():+.3f} +- {reads.std() / np.sqrt(len(reads)):.3f}  (weak value {weakR:+.3f})")
p("")
p("Reading it:")
p(" - A strong check in the middle gives an ordinary chance between 0 and 1.")
p(" - A gentle peek, averaged over the kept runs, reads ~2.7: '270% on the right'")
p("   and -170% on the left. No single reading says that; the average does.")
p(" - The odd value comes from the forward and backward states together.")

text = "\n".join(lines)
print(text)
with open(os.path.join(OUT, "output_stage3b.txt"), "w", encoding="utf-8") as fh:
    fh.write(text + "\n")

# ---------------------------------------------------------------
# Figures
# ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].plot(ts / T, forward, color=GREY, lw=2, ls="--", label="forward only (start)")
ax[0].plot(ts / T, abl, color=VIOLET, lw=2.5, label="start + end (ABL rule)")
ax[0].set_xlabel("time of the middle check, t / T   (T = end, half a tunnelling period)")
ax[0].set_ylabel("chance it was on the right")
ax[0].set_ylim(-0.03, 1.03)
ax[0].set_title("A. The glass: knowing the end changes the middle")
ax[0].legend()

ax[1].semilogx(sigmas, mean_read, "o-", color=CYAN, lw=2, label="average needle reading (kept runs)")
ax[1].axhline(weakR, color=VIOLET, ls="--", label=f"weak value = {weakR:.2f}")
ax[1].axhline(ablR, color=GREY, ls=":", label=f"strong check (ABL) = {ablR:.2f}")
ax[1].axhspan(0, 1, color=GREY, alpha=0.12, label="ordinary 0 to 100%")
ax[1].set_xlabel("needle width sigma  (left: strong check, right: gentle peek)")
ax[1].set_ylabel("'how much on the right'")
ax[1].set_title("B. The gentle peek reads more than 100%")
ax[1].legend(fontsize=9, loc="center right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figures", "fig12_backwards.png"), dpi=150, metadata={"Software": None})
print("\nSaved: output_stage3b.txt, fig12_backwards.png")
