"""
Double-well quantum simulation: tunnelling and "nudging"
=========================================================

Idea being modelled:
  A particle that is not "at" either side, only *could be* on either side,
  and that ends up on the other side of a barrier without ever having
  enough energy to go over it (tunnelling).

Units: hbar = 1, mass m = 1 (standard choice for simulations).

The physics, written out in full:

  Time-independent Schrodinger equation (the "no time" version):
      -(hbar^2 / 2m) * d^2 psi/dx^2  +  V(x) * psi(x)  =  E * psi(x)

  Double-well potential, with an optional tilt ("nudge") epsilon:
      V(x) = a * (x^2 - b^2)^2  +  epsilon * x

  On a grid, d^2 psi/dx^2 becomes
      (psi[i+1] - 2*psi[i] + psi[i-1]) / dx^2
  so the whole equation turns into a matrix problem:
      H @ psi = E * psi
  The eigenvectors of H are the allowed "blobs" (states) and the
  eigenvalues are their energies (the "steps").

  Time evolution (the full, time-dependent version):
      psi(x, t) = sum_n  c_n * exp(-i * E_n * t / hbar) * phi_n(x)
  where c_n = <phi_n | psi(x, 0)>  (how much of each state you start with).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------
# 1. Build the grid and the potential
# ---------------------------------------------------------------
N = 600                 # number of grid points
x = np.linspace(-4, 4, N)
dx = x[1] - x[0]

a, b = 1.0, 1.5         # well shape: minima at x = -b and x = +b


def potential(eps=0.0):
    """V(x) = a*(x^2 - b^2)^2 + eps*x"""
    return a * (x**2 - b**2) ** 2 + eps * x


# ---------------------------------------------------------------
# 2. Build the Hamiltonian matrix H = kinetic + potential
# ---------------------------------------------------------------
def hamiltonian(V):
    # kinetic part: -(1/2) * second-derivative matrix
    main = np.full(N, -2.0)
    off = np.ones(N - 1)
    D2 = (np.diag(main) + np.diag(off, 1) + np.diag(off, -1)) / dx**2
    T = -0.5 * D2
    return T + np.diag(V)


def solve(eps=0.0, n_states=6):
    V = potential(eps)
    H = hamiltonian(V)
    E, phi = np.linalg.eigh(H)          # eigenvalues sorted low -> high
    phi = phi / np.sqrt(dx)             # normalize so sum |phi|^2 dx = 1
    # fix sign so each state is positive on the right-hand side (tidier plots)
    for n in range(n_states):
        if phi[x > 0, n].sum() < 0:
            phi[:, n] *= -1
    return V, E[:n_states], phi[:, :n_states]


def prob_right(psi):
    """Probability of finding the particle on the right side (x > 0)."""
    return np.sum(np.abs(psi[x > 0]) ** 2) * dx


# ---------------------------------------------------------------
# 3. Symmetric wells, no nudge: the allowed states
# ---------------------------------------------------------------
V, E, phi = solve(eps=0.0)
barrier = potential(0.0)[N // 2]

print("=" * 60)
print("PART 1: Symmetric double well, no nudge")
print("=" * 60)
print(f"Barrier height V(0)            = {barrier:.4f}")
for n in range(4):
    side = "BELOW" if E[n] < barrier else "above"
    print(f"Energy step E_{n}               = {E[n]:.6f}   ({side} the barrier)"
          f"   P(right) = {prob_right(phi[:, n]):.3f}")
dE = E[1] - E[0]
period = 2 * np.pi / dE
print(f"\nTunnel splitting  dE = E_1 - E_0 = {dE:.6f}")
print(f"Tunnelling period T = 2*pi/dE    = {period:.3f} time units")
print("-> E_0 and E_1 are both below the barrier, yet each state is spread")
print("   50/50 over BOTH wells. It isn't on one side; it could be on either.")

# Figure 1: potential with the lowest states drawn at their energy
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, V, color="black", lw=2, label="V(x)")
colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
for n in range(4):
    ax.axhline(E[n], color=colors[n], lw=0.6, ls="--")
    ax.plot(x, E[n] + 0.6 * phi[:, n], color=colors[n], label=f"state {n}  (E={E[n]:.3f})")
ax.set_ylim(0, 12)
ax.set_xlabel("position x")
ax.set_ylabel("energy  /  wavefunction (shifted)")
ax.set_title("Double well: allowed states ('steps') and their shapes ('blobs')")
ax.legend(loc="upper center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_states.png"), dpi=150, metadata={"Software": None})
plt.close(fig)

# ---------------------------------------------------------------
# 4. Tunnelling: start on the LEFT and let time run
# ---------------------------------------------------------------
# (phi_0 - phi_1)/sqrt(2) sits almost entirely in the left well.
psi0 = (phi[:, 0] - phi[:, 1]) / np.sqrt(2)
c = phi.T @ psi0 * dx                     # c_n = <phi_n | psi0>

t = np.linspace(0, 2 * period, 400)
P_right = []
for ti in t:
    psi_t = phi @ (c * np.exp(-1j * E * ti))
    P_right.append(prob_right(psi_t))
P_right = np.array(P_right)

print("\n" + "=" * 60)
print("PART 2: Start on the left, no nudge, watch it tunnel")
print("=" * 60)
print(f"P(right) at t = 0              = {P_right[0]:.4f}")
i_half = np.argmin(np.abs(t - period / 2))
print(f"P(right) at t = T/2 = {t[i_half]:.2f}     = {P_right[i_half]:.4f}")
print(f"P(right) at t = T   = {t[np.argmin(np.abs(t - period))]:.2f}     = "
      f"{P_right[np.argmin(np.abs(t - period))]:.4f}")
print("-> The odds slosh left -> right -> left, though the energy never")
print("   gets over the hill. That's crossing without 'crossing'.")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, P_right, color="#d62728", label="P(right)")
ax.plot(t, 1 - P_right, color="#1f77b4", label="P(left)")
ax.set_xlabel("time")
ax.set_ylabel("probability")
ax.set_title("Tunnelling: the odds slosh between the two wells")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_tunnelling.png"), dpi=150, metadata={"Software": None})
plt.close(fig)

# Animation of |psi|^2 over one full period
frames = np.linspace(0, period, 80)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x, V / V.max() * 0.6, color="gray", lw=1, label="V(x) (scaled)")
line, = ax.plot([], [], color="#d62728", lw=2, label="|psi|^2")
txt = ax.text(0.02, 0.92, "", transform=ax.transAxes)
ax.set_xlim(x[0], x[-1]); ax.set_ylim(0, 0.75)
ax.set_xlabel("position x"); ax.set_title("Probability cloud tunnelling through the barrier")
ax.legend(loc="upper right")


def update(k):
    psi_t = phi @ (c * np.exp(-1j * E * frames[k]))
    line.set_data(x, np.abs(psi_t) ** 2)
    txt.set_text(f"t = {frames[k]:.1f}   P(right) = {prob_right(psi_t):.2f}")
    return line, txt


anim = FuncAnimation(fig, update, frames=len(frames), blit=True)
anim.save(os.path.join(OUT, "tunnelling.gif"), writer=PillowWriter(fps=15))
plt.close(fig)

# ---------------------------------------------------------------
# 5. The nudge: tilt one well and see where the ground state "decides"
# ---------------------------------------------------------------
eps_values = np.linspace(-5 * dE, 5 * dE, 101)
P_ground_right = []
for eps in eps_values:
    _, _, ph = solve(eps=eps, n_states=1)
    P_ground_right.append(prob_right(ph[:, 0]))
P_ground_right = np.array(P_ground_right)

print("\n" + "=" * 60)
print("PART 3: Nudge it - tilt the wells by epsilon * x")
print("=" * 60)
print("(negative epsilon lowers the RIGHT well, positive lowers the LEFT)")
for eps in [-5 * dE, -dE, -0.1 * dE, 0.0, 0.1 * dE, dE, 5 * dE]:
    _, _, ph = solve(eps=eps, n_states=1)
    print(f"epsilon = {eps:+.6f}  ({eps/dE:+5.1f} x dE)   "
          f"ground state P(right) = {prob_right(ph[:, 0]):.4f}")
print("-> With no nudge it's 50/50. A nudge about the size of dE is enough")
print("   to make it 'choose' a side. A tiny push decides a balanced system.")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(eps_values / dE, P_ground_right, color="#2ca02c", lw=2)
ax.axhline(0.5, color="gray", ls=":")
ax.axvline(0, color="gray", ls=":")
ax.set_xlabel("nudge  epsilon / dE   (negative = right well deeper)")
ax.set_ylabel("P(right) in lowest state")
ax.set_title("How big a nudge does it take to 'decide' a side?")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_nudge.png"), dpi=150, metadata={"Software": None})
plt.close(fig)

# Nudged tunnelling: start on the left with a small tilt
print("\n" + "=" * 60)
print("PART 4: Start on the left WITH a nudge - does it still cross?")
print("=" * 60)
fig, ax = plt.subplots(figsize=(8, 4))
for frac, col in [(0.0, "#d62728"), (0.5, "#ff7f0e"), (2.0, "#9467bd")]:
    _, En, phn = solve(eps=frac * dE)
    cn = phn.T @ psi0 * dx
    Pr = np.array([prob_right(phn @ (cn * np.exp(-1j * En * ti))) for ti in t])
    ax.plot(t, Pr, color=col, label=f"nudge = {frac} x dE")
    print(f"nudge = {frac:>3} x dE   max P(right) reached = {Pr.max():.4f}")
print("-> The bigger the tilt (against crossing), the less of the cloud")
print("   makes it over. The wells fall 'out of tune' with each other.")
ax.set_xlabel("time"); ax.set_ylabel("P(right)")
ax.set_title("Tunnelling with a nudge: tilting the wells blocks the crossing")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_nudged_tunnelling.png"), dpi=150, metadata={"Software": None})
plt.close(fig)

print("\nSaved: fig1_states.png, fig2_tunnelling.png, tunnelling.gif,")
print("       fig3_nudge.png, fig4_nudged_tunnelling.png")
