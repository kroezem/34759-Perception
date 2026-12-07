"""Diagrams for the state-estimation page. Run: ../.venv/bin/python diagrams/state_estimation.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
from scipy import ndimage

OUT = Path(__file__).resolve().parents[1] / "images" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
PRIOR, MEAS, POST, PRED, INK, MUTED, BAD = "#2f6db5", "#d23b2f", "#2e9e5b", "#e8833a", "#1d1f23", "#6b7280", "#d23b2f"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("wrote", name)


def gauss(x, mu, var):
    return np.exp(-(x - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)


WORLD = ["green", "red", "red", "green", "green"]
CELL_C = {"green": "#7cc48f", "red": "#e07a70"}


def cells(ax, vals, title, color=PRIOR, fmt="{:.3f}"):
    ax.bar(range(5), vals, color=color, edgecolor="k", lw=.6)
    for i, v in enumerate(vals):
        ax.text(i, v + .01, fmt.format(v), ha="center", va="bottom", fontsize=10.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"x{i+1}\n{WORLD[i]}" for i in range(5)], fontsize=10)
    for i, t in enumerate(ax.get_xticklabels()): t.set_color("#2e7d4a" if WORLD[i] == "green" else "#b3261e")
    ax.set_ylim(0, max(vals) * 1.3 + .02); ax.set_title(title, loc="left", fontsize=12)


# 1. histogram measurement update ---------------------------------------------------------------
def hist_sense():
    prior = np.full(5, .2)
    lik = np.array([.2 if w == "green" else .6 for w in WORLD])
    un = prior * lik
    post = un / un.sum()
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.2))
    cells(axs[0], prior, "1. prior p(x): uniform, 1/5 each")
    cells(axs[1], lik, "2. likelihood p(z=red | x)\n0.6 if red cell, 0.2 if green", color=MEAS, fmt="{:.1f}")
    cells(axs[2], un, f"3. prior × likelihood (unnormalised)\nsum = {un.sum():.2f} = p(z), the evidence", color=PRED, fmt="{:.2f}")
    cells(axs[3], post, "4. divide by 0.36 → posterior p(x | z)\nsums to 1 again", color=POST)
    save(fig, "se_hist_sense.png")


# 2. histogram motion update ------------------------------------------------------------------------
def hist_move():
    p = np.array([.1, .6, .1, .1, .1])
    exact = np.roll(p, 1)
    unc = ndimage.convolve1d(np.roll(p, 1), [.1, .8, .1], mode="wrap")
    many = p.copy()
    for _ in range(60):
        many = ndimage.convolve1d(np.roll(many, 1), [.1, .8, .1], mode="wrap")
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.2))
    cells(axs[0], p, "belief before moving")
    cells(axs[1], exact, "move U=1 EXACTLY: np.roll(p, 1)\nsame shape, just shifted (wraps around)", color=PRED)
    cells(axs[2], unc, "move U=1 with uncertainty [0.1, 0.8, 0.1]\nshifted AND spread out: information lost", color=PRED)
    cells(axs[3], many, "after 60 uncertain moves, no sensing\n→ uniform: we know nothing", color=MUTED)
    save(fig, "se_hist_move.png")


# 3. Gaussian update ----------------------------------------------------------------------------------
def gauss_update():
    x = np.linspace(2, 20, 600)
    fig, axs = plt.subplots(1, 3, figsize=(19, 4.6))
    for ax, (mu, s2, nu, r2) in zip(axs, [(10, 4, 12, 4), (10, 8, 13, 2), (6, 1, 16, 1)]):
        m = (r2 * mu + s2 * nu) / (s2 + r2); v = s2 * r2 / (s2 + r2)
        ax.plot(x, gauss(x, mu, s2), c=PRIOR, lw=2.2, label=f"prior  μ={mu}, σ²={s2}")
        ax.plot(x, gauss(x, nu, r2), c=MEAS, lw=2.2, label=f"measurement  ν={nu}, r²={r2}")
        ax.plot(x, gauss(x, m, v), c=POST, lw=2.8, label=f"posterior  μ'={m:g}, σ'²={v:g}")
        ax.axvline(m, c=POST, ls=":", lw=1)
        ax.legend(frameon=False, fontsize=10, loc="upper right"); ax.set_yticks([]); ax.set_xlabel("position x")
    axs[0].set_title("Equal uncertainty → posterior mean exactly halfway", loc="left")
    axs[1].set_title("Measurement more precise → posterior pulled toward it", loc="left")
    axs[2].set_title("Strong disagreement → posterior is narrow and\nin a place NEITHER believed. Model is suspect.", loc="left")
    save(fig, "se_gauss_update.png")


# 4. Gaussian predict ---------------------------------------------------------------------------------
def gauss_predict():
    x = np.linspace(-2, 30, 600)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, gauss(x, 8, 4), c=PRIOR, lw=2.4, label="belief now  μ=8, σ²=4")
    ax.plot(x, gauss(x, 18, 10), c=PRED, lw=2.4, label="after moving +10 (motion variance 6):  μ=8+10=18, σ²=4+6=10")
    ax.add_patch(FancyArrowPatch((8, .21), (18, .21), arrowstyle="-|>", mutation_scale=14, color=INK))
    ax.text(13, .218, "move +10", ha="center")
    ax.legend(frameon=False, loc="upper right"); ax.set_yticks([]); ax.set_xlabel("position x"); ax.set_ylim(0, .26)
    ax.set_title("Prediction: means ADD, variances ADD. The belief moves and gets wider.", loc="left")
    save(fig, "se_gauss_predict.png")


# 5. Kalman cycle ----------------------------------------------------------------------------------------
def kf_cycle():
    fig, ax = plt.subplots(figsize=(13, 4.6)); ax.axis("off")
    def box(x, y, w, h, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15", fc=fc, ec="#888"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=12.5, family="DejaVu Sans Mono")
    box(0, 1.2, 4.6, 2.3, "PREDICT (move)\n\nx⁻ = F x + u\nP⁻ = F P Fᵀ + Q\n\nuncertainty GROWS", "#fdebd9")
    box(7.2, 0.9, 5.6, 2.9, "UPDATE (sense) — only if z exists\n\ny = z − H x⁻\nS = H P⁻ Hᵀ + R\nK = P⁻ Hᵀ S⁻¹\nx = x⁻ + K y\nP = (I − K H) P⁻\n\nuncertainty SHRINKS", "#dff0e5")
    ax.add_patch(FancyArrowPatch((4.7, 3.0), (7.1, 3.0), arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.8, connectionstyle="arc3,rad=-.25"))
    ax.add_patch(FancyArrowPatch((7.1, 1.6), (4.7, 1.6), arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.8, connectionstyle="arc3,rad=-.25"))
    ax.text(5.9, 3.75, "x⁻, P⁻", ha="center", fontsize=12); ax.text(5.9, .65, "x, P  (next time step)", ha="center", fontsize=12)
    ax.text(5.9, 2.3, "no measurement?\nskip UPDATE,\nkeep x⁻, P⁻", ha="center", fontsize=10.5, color=BAD)
    ax.set_xlim(-.2, 13); ax.set_ylim(.3, 4.2)
    save(fig, "se_kf_cycle.png")


# 6. position-velocity covariance ellipses ----------------------------------------------------------------
def ellipse(ax, mean, cov, color, label, lw=2.2, ls="-"):
    vals, vecs = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * 2 * np.sqrt(vals[1]), 2 * 2 * np.sqrt(vals[0])
    ax.add_patch(Ellipse(mean, w, h, angle=ang, fill=False, ec=color, lw=lw, ls=ls, label=label))
    ax.scatter(*mean, c=color, s=30, zorder=3)


def pos_vel():
    F = np.array([[1, 1], [0, 1.]]); H = np.array([[1, 0.]]); R = np.array([[0.05]])
    x0, P0 = np.array([1, 0.]), np.diag([0.02, 1.0])
    xp, Pp = F @ x0, F @ P0 @ F.T
    S = H @ Pp @ H.T + R; K = Pp @ H.T @ np.linalg.inv(S)
    z = np.array([2.0]); xu = xp + (K @ (z - H @ xp)).ravel(); Pu = (np.eye(2) - K @ H) @ Pp
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.8), sharex=True, sharey=True, gridspec_kw={"wspace": .12})
    for ax in axs:
        ax.set_xlabel("position x"); ax.set_xlim(-1, 5); ax.set_ylim(-2.6, 2.6); ax.axhline(0, c="#ddd", lw=.8)
    axs[0].set_ylabel("velocity ẋ")
    ellipse(axs[0], x0, P0, PRIOR, "prior: x = 1 known well, ẋ unknown")
    axs[0].set_title("t=1: position known, velocity NOT\n(tall ellipse: any velocity plausible)", loc="left")
    ellipse(axs[1], x0, P0, PRIOR, "prior", lw=1, ls=":")
    ellipse(axs[1], xp, Pp, PRED, "predicted: x⁻ = x + ẋ  (tilted!)")
    axs[1].set_title("predict, F=[[1,1],[0,1]]: faster → further.\nEllipse TILTS: x and ẋ now correlated", loc="left")
    ellipse(axs[2], xp, Pp, PRED, "predicted", lw=1, ls=":")
    axs[2].axvspan(2 - .3, 2 + .3, color=MEAS, alpha=.15, label="measurement z=2 (position only)")
    ellipse(axs[2], xu, Pu, POST, f"posterior: x≈{xu[0]:.2f}, ẋ≈{xu[1]:.2f}")
    axs[2].set_title("update with z=2 (position only):\nthe tilt makes VELOCITY known too (≈1)", loc="left")
    for ax in axs: ax.legend(frameon=False, fontsize=10, loc="lower right")
    save(fig, "se_pos_vel.png")


# 7. missing measurements ----------------------------------------------------------------------------------
def missing():
    rng = np.random.default_rng(4)
    T = 30; true = 0.5 * np.arange(T) + 2
    z = true + rng.normal(0, .6, T); z[12:19] = np.nan
    F = np.array([[1, 1], [0, 1.]]); H = np.array([[1, 0.]]); Q = np.diag([.01, .01]); R = np.array([[.36]])
    x, P = np.array([0, 0.]), np.diag([100, 100.])
    xs, ps = [], []
    for k in range(T):
        if k: x, P = F @ x, F @ P @ F.T + Q
        if not np.isnan(z[k]):
            S = H @ P @ H.T + R; K = P @ H.T @ np.linalg.inv(S); x = x + (K @ (z[k:k+1] - H @ x)); P = (np.eye(2) - K @ H) @ P
        xs.append(x.copy()); ps.append(P[0, 0])
    xs, ps = np.array(xs), np.array(ps)
    fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axs[0].plot(true, c="#bbb", lw=2, label="true position")
    axs[0].scatter(range(T), z, c=MEAS, s=22, label="measurements (gap = detector missed)")
    axs[0].plot(xs[:, 0], c=POST, lw=2.2, label="Kalman estimate")
    axs[0].fill_between(range(T), xs[:, 0] - 2 * np.sqrt(ps), xs[:, 0] + 2 * np.sqrt(ps), color=POST, alpha=.15, label="± 2 std")
    axs[0].axvspan(11.5, 18.5, color="#f3e3c3", alpha=.5)
    axs[0].legend(frameon=False, loc="upper left"); axs[0].set_ylabel("position")
    axs[0].set_title("Missing measurements: keep PREDICTING (estimate coasts at constant velocity), skip the update", loc="left")
    axs[1].plot(ps, c=PRED, lw=2.2); axs[1].axvspan(11.5, 18.5, color="#f3e3c3", alpha=.5)
    axs[1].set_ylabel("P[0,0]\n(position variance)"); axs[1].set_xlabel("time step")
    axs[1].text(15, ps.max() * .5, "grows every predict-only step\n(+Q and velocity uncertainty)", ha="center")
    save(fig, "se_missing.png")


# 8. Q vs R ---------------------------------------------------------------------------------------------
def q_vs_r():
    rng = np.random.default_rng(2)
    T = 60; t = np.arange(T); true = np.where(t < 30, 0.3 * t, 9 - 0.4 * (t - 30))
    z = true + rng.normal(0, .8, T)
    def run(q, r):
        F = np.array([[1, 1], [0, 1.]]); H = np.array([[1, 0.]]); Q = np.eye(2) * q; R = np.array([[r]])
        x, P = np.array([0, 0.]), np.eye(2) * 10; out = []
        for k in range(T):
            if k: x, P = F @ x, F @ P @ F.T + Q
            S = H @ P @ H.T + R; K = P @ H.T @ np.linalg.inv(S); x = x + K @ (z[k:k+1] - H @ x); P = (np.eye(2) - K @ H) @ P
            out.append(x[0])
        return np.array(out)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.plot(true, c="#bbb", lw=3, label="true")
    ax.scatter(t, z, c=MEAS, s=12, alpha=.6, label="measurements")
    ax.plot(run(1, .64), c=PRED, lw=2, label="large Q / small R: trusts measurements → follows noise, reacts fast")
    ax.plot(run(1e-4, 5), c=PRIOR, lw=2, label="small Q / large R: trusts the model → smooth, lags at the turn")
    ax.legend(frameon=False, fontsize=10.5, loc="lower center"); ax.set_xlabel("time step"); ax.set_ylabel("position")
    ax.set_title("Tuning: Q = how much the motion model may be wrong, R = how noisy the sensor is", loc="left")
    save(fig, "se_q_vs_r.png")


# 9. unimodal vs multimodal -------------------------------------------------------------------------------
def modality():
    x = np.linspace(0, 10, 500)
    two = .5 * gauss(x, 3, .15) + .5 * gauss(x, 7, .15)
    fig, axs = plt.subplots(1, 2, figsize=(15, 4))
    axs[0].fill_between(x, two, color=POST, alpha=.4); axs[0].plot(x, two, c=POST)
    for d in (3, 7): axs[0].text(d, two.max() * 1.02, "door", ha="center")
    axs[0].set_title("Histogram / particle filter: TWO peaks allowed\n(robot saw a door; there are two doors)", loc="left")
    axs[1].plot(x, gauss(x, 5, 4.2), c=PRIOR, lw=2.4); axs[1].axvline(5, c=BAD, ls="--")
    axs[1].text(5.1, .17, "Kalman mean = between the doors,\nwhere the robot certainly is NOT", color=BAD)
    axs[1].set_title("Kalman filter: ONE Gaussian (unimodal)\ncannot represent 'either here or there'", loc="left")
    for ax in axs: ax.set_yticks([]); ax.set_xlabel("position")
    save(fig, "se_modality.png")


# 10. particle filter -----------------------------------------------------------------------------------
def particles():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 10, 60)
    w = .5 * gauss(p, 3, .3) + .5 * gauss(p, 7, .3) + 1e-3; w /= w.sum()
    idx = rng.choice(60, 60, p=w); r = p[idx] + rng.normal(0, .1, 60)
    fig, axs = plt.subplots(1, 3, figsize=(18, 3.4), sharex=True)
    axs[0].scatter(p, np.zeros_like(p), s=40, c=PRIOR); axs[0].set_title("1. particles = guesses of the state\n(after moving: each moved with random noise)", loc="left")
    axs[1].scatter(p, np.zeros_like(p), s=4000 * w, c=PRED, alpha=.7); axs[1].set_title("2. weight each by measurement likelihood\n(size = weight), normalise weights to sum 1", loc="left")
    axs[2].scatter(r, rng.uniform(-.2, .2, 60), s=30, c=POST); axs[2].set_title("3. resample: draw 60 new particles in proportion\nto weight → they gather where the evidence is", loc="left")
    for ax in axs: ax.set_yticks([]); ax.set_ylim(-.5, .5); ax.set_xlabel("position")
    save(fig, "se_particles.png")


if __name__ == "__main__":
    for f in [hist_sense, hist_move, gauss_update, gauss_predict, kf_cycle, pos_vel, missing, q_vs_r, modality, particles]:
        f()
