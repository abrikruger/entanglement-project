"""
Stage 2: two entangled particles, one double well each
======================================================

Builds on double_well.py (Stage 1). Same well, same units (hbar = 1, m = 1):
    V(x) = a * (x^2 - b^2)^2 + eps * x,   a = 1, b = 1.5

The new math
-------------
1. Two particles: the tensor product.
   One particle has two sides, L or R. Two particles together have
   2 x 2 = 4 joint options: LL, LR, RL, RR. A two-particle state is a
   table of numbers C[i, j] = amplitude for "A in state i, B in state j":
       Psi(xA, xB) = sum_ij  C[i, j] * phi_i(xA) * phi_j(xB)

2. Does it factor?
   A state that factors is "A does its thing, B does its thing":
       Psi = psi_A(xA) * psi_B(xB)   <=>   C = outer(u, v)   <=>   rank(C) = 1
   For the 2 x 2 L/R table the test is just the determinant:
       C_LL * C_RR - C_LR * C_RL = 0    means it factors.
   The singular values s_k of C (the "Schmidt numbers") measure how far
   from factoring it is. Entanglement entropy, in bits:
       S = - sum_k  s_k^2 * log2(s_k^2)
   S = 0 for a state that factors, S = 1 bit for a fully entangled pair.

3. Coupling: how entanglement is made.
   Two particles that push on each other (like two charges) get an extra
   energy term  g * xA * xB. The two-particle Hamiltonian is
       H = H_A (x) I  +  I (x) H_B  +  g * xA (x) xB
   With g > 0, "opposite sides" (one at -b, one at +b) has lower energy.
   J = g * b^2 is the size of that energy, compared with the tunnel
   splitting dE from Stage 1.

To keep the matrices small, each particle uses its K lowest Stage 1
states as its basis (K = 10 is far more than the 2 that matter).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
VIOLET, CYAN, NAVY, GREY = "#7b3fe4", "#1aa3c9", "#1b1042", "#9a96b8"

# ---------------------------------------------------------------
# 0. One particle, exactly as in Stage 1
# ---------------------------------------------------------------
N = 600
x = np.linspace(-4, 4, N)
dx = x[1] - x[0]
a, b = 1.0, 1.5
K = 10


def one_particle(eps=0.0):
    V = a * (x**2 - b**2) ** 2 + eps * x
    D2 = (np.diag(np.full(N, -2.0)) + np.diag(np.ones(N - 1), 1)
          + np.diag(np.ones(N - 1), -1)) / dx**2
    E, phi = np.linalg.eigh(-0.5 * D2 + np.diag(V))
    phi = phi[:, :K] / np.sqrt(dx)
    for n in range(K):
        if phi[x > 0, n].sum() < 0:
            phi[:, n] *= -1
    return E[:K], phi


E, phi = one_particle()
dE = E[1] - E[0]

# Operators written in the K-state basis: <phi_m | O | phi_n>
def in_basis(f, ph=phi):
    return ph.T @ (f[:, None] * ph) * dx

X = in_basis(x)                               # position
PR = in_basis((x > 0).astype(float))          # "is it on the right?"
PL = in_basis((x < 0).astype(float))          # "is it on the left?"

# Left and right "boxes" from Stage 1: L = (phi0 - phi1)/sqrt2, R = (phi0 + phi1)/sqrt2
Lvec = np.zeros(K); Lvec[0], Lvec[1] = 1 / np.sqrt(2), -1 / np.sqrt(2)
Rvec = np.zeros(K); Rvec[0], Rvec[1] = 1 / np.sqrt(2), 1 / np.sqrt(2)


def entropy_bits(C):
    s = np.linalg.svd(C, compute_uv=False)
    p = s**2 / np.sum(s**2)
    p = p[p > 1e-14]
    return max(0.0, float(-np.sum(p * np.log2(p))))


def side_table(C):
    """2 x 2 table of P(A side, B side), rows A = L, R and columns B = L, R."""
    P = np.zeros((2, 2))
    for i, PA in enumerate([PL, PR]):
        for j, PB in enumerate([PL, PR]):
            P[i, j] = np.real(np.sum(np.conj(C) * (PA @ C @ PB.T)))
    return P


def lr_table(C):
    """Amplitudes C_LL, C_LR, C_RL, C_RR as a 2 x 2 table."""
    B2 = np.stack([Lvec, Rvec])
    return B2 @ C @ B2.T


def real_space(C):
    return phi @ C @ phi.T                       # Psi(xA, xB)


# ---------------------------------------------------------------
# 1. Four joint options, and the factor test
# ---------------------------------------------------------------
product = np.outer(Lvec, (Lvec + Rvec) / np.sqrt(2))       # A on left, B undecided
both_undecided = np.outer((Lvec + Rvec) / np.sqrt(2), (Lvec + Rvec) / np.sqrt(2))
bell = (np.outer(Lvec, Rvec) + np.outer(Rvec, Lvec)) / np.sqrt(2)   # (LR + RL)/sqrt2

print("=" * 64)
print("PART 1: Two particles, four joint options (LL, LR, RL, RR)")
print("=" * 64)
for name, C in [("A left, B undecided   ", product),
                ("both undecided        ", both_undecided),
                ("entangled (LR+RL)/sqrt2", bell)]:
    T = lr_table(C)
    det = T[0, 0] * T[1, 1] - T[0, 1] * T[1, 0]
    print(f"{name}:  C_LL={T[0,0]:+.3f}  C_LR={T[0,1]:+.3f}  C_RL={T[1,0]:+.3f}"
          f"  C_RR={T[1,1]:+.3f}   det={det:+.3f}   S={entropy_bits(C):.3f} bits")
print("-> det = 0 means the table is (A's column) x (B's row): it factors.")
print("   The entangled state has det = -0.5. No choice of separate states")
print("   for A and B can make it, and its entropy is a full 1 bit.")

# Figure 5: where the pair can be found, |Psi(xA, xB)|^2
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, C, title in [(axes[0], both_undecided, "Both undecided (factors)"),
                     (axes[1], bell, "Entangled (LR + RL)/√2")]:
    D = np.abs(real_space(C)) ** 2
    ax.imshow(D.T, origin="lower", extent=[x[0], x[-1], x[0], x[-1]],
              cmap="magma", aspect="equal")
    ax.axhline(0, color="white", lw=0.5, alpha=0.5); ax.axvline(0, color="white", lw=0.5, alpha=0.5)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_xlabel("position of A"); ax.set_ylabel("position of B"); ax.set_title(title)
fig.suptitle("Where the pair can be found: |Ψ(x_A, x_B)|²")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_joint_density.png"), dpi=150, metadata={"Software": None})
plt.close(fig)

# ---------------------------------------------------------------
# 2. Measure A, then check B (10,000 runs)
# ---------------------------------------------------------------
rng = np.random.default_rng(7)
SHOTS = 10_000


def measure_A_then_B(C):
    counts = np.zeros((2, 2), dtype=int)
    for _ in range(SHOTS):
        # P(A on left) = <Psi| PL (x) I |Psi>
        pAL = np.real(np.sum(np.conj(C) * (PL @ C)))
        a_side = 0 if rng.random() < pAL else 1
        # collapse: keep only the part of Psi where A is on that side
        Ca = (PL if a_side == 0 else PR) @ C
        Ca = Ca / np.linalg.norm(Ca)
        pBL = np.real(np.sum(np.conj(Ca) * (Ca @ PL.T)))
        b_side = 0 if rng.random() < pBL else 1
        counts[a_side, b_side] += 1
    return counts


print("\n" + "=" * 64)
print(f"PART 2: Measure A, then check B ({SHOTS:,} runs each)")
print("=" * 64)
results = {}
for name, C in [("both undecided", both_undecided), ("entangled", bell)]:
    n = measure_A_then_B(C)
    results[name] = n
    opp = (n[0, 1] + n[1, 0]) / SHOTS
    print(f"{name:15s}  A=L,B=L {n[0,0]:5d}   A=L,B=R {n[0,1]:5d}   "
          f"A=R,B=L {n[1,0]:5d}   A=R,B=R {n[1,1]:5d}   opposite: {opp:.1%}")
print("-> Undecided pair: knowing A tells you nothing about B (about 50/50).")
print("   Entangled pair: A on its own is still a coin flip, but B lands on")
print("   the opposite side almost every time.")

fig, ax = plt.subplots(figsize=(8, 4))
labels = ["A=L, B=L", "A=L, B=R", "A=R, B=L", "A=R, B=R"]
w = 0.38
xs = np.arange(4)
ax.bar(xs - w / 2, results["both undecided"].ravel(), w, color=GREY, label="both undecided")
ax.bar(xs + w / 2, results["entangled"].ravel(), w, color=VIOLET, label="entangled")
ax.set_xticks(xs, labels); ax.set_ylabel(f"count out of {SHOTS:,}")
ax.set_title("Measure A, then check B")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig6_measurements.png"), dpi=150, metadata={"Software": None})
plt.close(fig)

# ---------------------------------------------------------------
# 3. Bell test (CHSH), using waiting time as the measurement setting
# ---------------------------------------------------------------
# Letting a particle tunnel for time t before checking its side is the
# same as measuring it along a tilted direction (angle dE * t).
# Correlation E = <Z_A Z_B>, with Z = PR - PL (+1 right, -1 left).
Z = PR - PL


def corr(C, tA, tB):
    CA = np.exp(-1j * E * tA)[:, None] * C * np.exp(-1j * E * tB)[None, :]
    return np.real(np.sum(np.conj(CA) * (Z @ CA @ Z.T)))


T = 2 * np.pi / dE
ts = np.linspace(0, T / 2, 49)
Emat = np.array([[corr(bell, ta, tb) for tb in ts] for ta in ts])
# try every combination of settings (a, a', b, b') at once
Sall = np.abs(Emat[:, None, :, None] - Emat[:, None, None, :]
              + Emat[None, :, :, None] + Emat[None, :, None, :])
i, i2, j, j2 = np.unravel_index(np.argmax(Sall), Sall.shape)
best, best_set = Sall[i, i2, j, j2], (ts[i], ts[i2], ts[j], ts[j2])

print("\n" + "=" * 64)
print("PART 3: Bell test (CHSH) on the entangled pair")
print("=" * 64)
print("Setting = how long each particle tunnels before its side is checked.")
print(f"Best settings: A waits {best_set[0]:.1f} or {best_set[1]:.1f}, "
      f"B waits {best_set[2]:.1f} or {best_set[3]:.1f} (time units)")
print(f"CHSH value S = |E(a,b) - E(a,b') + E(a',b) + E(a',b')| = {best:.3f}")
print("Any 'decided in advance' (hidden-answer) model gives S <= 2.")
print(f"Quantum limit 2*sqrt(2) = {2*np.sqrt(2):.3f}")
print("-> The pair beats 2. The sides were not fixed before measuring.")

# ---------------------------------------------------------------
# 4. Coupling makes entanglement: the pair's lowest state
# ---------------------------------------------------------------
I = np.eye(K)


def two_particle_H(J, epsA=0.0, epsB=0.0):
    g = J / b**2
    EA = np.diag(E) + epsA * X
    EB = np.diag(E) + epsB * X
    return np.kron(EA, I) + np.kron(I, EB) + g * np.kron(X, X)


def ground(H):
    w, v = np.linalg.eigh(H)
    return w, v[:, 0].reshape(K, K)


print("\n" + "=" * 64)
print("PART 4: Let the particles push on each other (coupling J)")
print("=" * 64)
J_vals = np.linspace(0, 6 * dE, 121)
S_J, opp_J = [], []
for J in J_vals:
    _, C = ground(two_particle_H(J))
    S_J.append(entropy_bits(C))
    P = side_table(C)
    opp_J.append(P[0, 1] + P[1, 0])
for J in [0, 0.25 * dE, 0.5 * dE, dE, 2 * dE, 5 * dE]:
    _, C = ground(two_particle_H(J))
    P = side_table(C)
    print(f"J = {J/dE:4.2f} x dE   entropy S = {entropy_bits(C):.3f} bits   "
          f"P(opposite sides) = {P[0,1]+P[1,0]:.3f}")
print("-> No push: the lowest state factors (S = 0). A push about the size of")
print("   dE is enough to lock the pair into 'opposite sides' and S nears 1 bit.")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(J_vals / dE, S_J, color=VIOLET, lw=2, label="entanglement S (bits)")
ax.plot(J_vals / dE, opp_J, color=CYAN, lw=2, ls="--", label="P(opposite sides)")
ax.axhline(0.5, color=GREY, ls=":", lw=1)
ax.set_xlabel("coupling  J / dE"); ax.set_ylim(0, 1.05)
ax.set_title("The pair's lowest state: coupling creates entanglement")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig7_coupling.png"), dpi=150, metadata={"Software": None})
plt.close(fig)

# ---------------------------------------------------------------
# 5. Switch the coupling on and watch entanglement grow
# ---------------------------------------------------------------
J0 = 2 * dE
w, v = np.linalg.eigh(two_particle_H(J0))
start = np.outer(Lvec, Rvec).ravel().astype(complex)     # A left, B right: factors
cs = v.T @ start
t_grow = np.linspace(0, 2 * T, 400)
S_t, PAR_t, OPP_t = [], [], []
for t in t_grow:
    C = (v @ (cs * np.exp(-1j * w * t))).reshape(K, K)
    S_t.append(entropy_bits(C))
    P = side_table(C)
    PAR_t.append(P[1].sum()); OPP_t.append(P[0, 1] + P[1, 0])

print("\n" + "=" * 64)
print(f"PART 5: Start A left, B right (factors), coupling J = {J0/dE:.0f} x dE")
print("=" * 64)
k = int(np.argmax(S_t))
print(f"S at t = 0 = {S_t[0]:.3f} bits,  largest S = {S_t[k]:.3f} bits at t = {t_grow[k]:.1f}"
      f"  (P(A right) = {PAR_t[k]:.2f} there)")
print(f"P(A right) at t = {t_grow[-1]:.0f}: {PAR_t[-1]:.2f};  "
      f"P(opposite sides) never drops below {min(OPP_t):.2f}")
print("-> The pair starts separate. Pushing apart keeps them on opposite")
print("   sides, so they can only tunnel together: LR slowly turns into RL.")
print("   Halfway through the swap the pair is close to (LR + RL)/sqrt2,")
print("   fully entangled, and it untangles again as the swap completes.")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t_grow, S_t, color=VIOLET, lw=2, label="entanglement S (bits)")
ax.plot(t_grow, PAR_t, color=CYAN, lw=1.5, ls="--", label="P(A on right)")
ax.plot(t_grow, OPP_t, color=GREY, lw=1.2, ls=":", label="P(opposite sides)")
ax.set_xlabel("time"); ax.set_ylim(0, 1.05)
ax.set_title("Coupled pair swaps sides together; entanglement peaks mid-swap")
ax.legend(loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig8_growth.png"), dpi=150, metadata={"Software": None})
plt.close(fig)

# ---------------------------------------------------------------
# 6. Stretch: nudge particle A only
# ---------------------------------------------------------------
print("\n" + "=" * 64)
print(f"PART 6: Nudge particle A only (coupling J = {J0/dE:.0f} x dE)")
print("=" * 64)
print("(positive nudge lowers A's LEFT well, as in Stage 1)")
eps_vals = np.linspace(-6 * dE, 6 * dE, 121)
PA_R, PB_R, S_e = [], [], []
for eps in eps_vals:
    _, C = ground(two_particle_H(J0, epsA=eps))
    P = side_table(C)
    PA_R.append(P[1].sum()); PB_R.append(P[:, 1].sum()); S_e.append(entropy_bits(C))
for eps in [0, 0.1 * dE, 0.5 * dE, dE, 3 * dE]:
    _, C = ground(two_particle_H(J0, epsA=eps))
    P = side_table(C)
    print(f"nudge on A = {eps/dE:4.1f} x dE   P(A right) = {P[1].sum():.3f}   "
          f"P(B right) = {P[:,1].sum():.3f}   S = {entropy_bits(C):.3f} bits")
print("-> Nudging A alone decides B too: A goes left, B goes right.")
print("   Once both are decided the pair no longer needs to be entangled,")
print("   so S falls back towards 0.")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(eps_vals / dE, PA_R, color=NAVY, lw=2, label="P(A on right)")
ax.plot(eps_vals / dE, PB_R, color=CYAN, lw=2, label="P(B on right)")
ax.plot(eps_vals / dE, S_e, color=VIOLET, lw=2, ls="--", label="entanglement S (bits)")
ax.axvline(0, color=GREY, ls=":", lw=1)
ax.set_xlabel("nudge on A only  ε / dE   (positive = A's left well deeper)")
ax.set_ylim(0, 1.05)
ax.set_title("Nudge one particle, and both pick a side")
ax.legend(loc="center right", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig9_one_sided_nudge.png"), dpi=150, metadata={"Software": None})
plt.close(fig)

print("\nSaved: fig5_joint_density.png, fig6_measurements.png, fig7_coupling.png,")
print("       fig8_growth.png, fig9_one_sided_nudge.png")
