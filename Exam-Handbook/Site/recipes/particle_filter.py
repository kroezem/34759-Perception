# RECIPE: minimal 1D particle filter (to understand / check the sample-weight-resample loop)
# Use when: a question asks what happens in each particle-filter step, or to simulate one on a small example.
import numpy as np

# ============ INPUT ===================================================================
rng = np.random.default_rng(0)
N = 500                                   # number of particles
particles = rng.uniform(0, 10, N)         # initial guesses of position (no idea where we are)
doors = np.array([3.0, 7.0])              # the robot's sensor says "door" near these positions
moves = [1.0, 1.0, 1.0]                   # commanded motion each step
motion_std = 0.2                          # motion noise (std dev)
sensor = ["door", "none", "none"]         # what the sensor reports after each move
sensor_std = 0.4
# =====================================================================================


def likelihood(x, reading):
    near = np.exp(-np.min((x[:, None] - doors) ** 2, axis=1) / (2 * sensor_std ** 2))   # 1 at a door, ~0 far away
    return near if reading == "door" else 1.05 - near


for k, (u, reading) in enumerate(zip(moves, sensor)):
    particles = particles + u + rng.normal(0, motion_std, N)     # 1. sample motion for every particle
    w = likelihood(particles, reading)                           # 2. weight by measurement likelihood
    w = w / w.sum()                                              # 3. normalise
    n_eff = 1 / np.sum(w ** 2)                                   #    effective sample size
    idx = rng.choice(N, N, p=w)                                  # 4. resample in proportion to weight
    particles = particles[idx]
    hist, edges = np.histogram(particles, bins=10, range=(0, 12))
    print(f"step {k}: sensed {reading:5s}  N_eff={n_eff:6.1f}  histogram over [0,12]: {hist}")
# HOW TO READ: after "door" the particles split into TWO clusters (multimodal) — a Kalman filter cannot do that.
