# RECIPE: histogram (discrete Bayes) filter: robot in a row of cells, sense colours, move left/right
# Use when: "cells", "grid", "probability of being in each cell", "P(hit)", "P(miss)", "move U cells".
import numpy as np
from scipy import ndimage
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT: replace with the exam's data ====================================
world = ["green", "red", "red", "green", "green"]   # what each cell looks like
p = np.full(len(world), 1 / len(world))            # prior: uniform unless told otherwise
p_hit, p_miss = 0.6, 0.2       # P(sensor says colour c | cell IS c) and P(says c | cell is NOT c)
measurements = ["red", "green"]  # sensed in this order
motions = [1, 1]                 # after each measurement, move this many cells to the right (+) / left (-)
kernel = [0.1, 0.8, 0.1]         # motion uncertainty: undershoot by 1, exact, overshoot by 1. [0,1,0] = exact
CYCLIC = True                    # world wraps around (last cell -> first). Slides and exercise: True
ORDER = "sense_then_move"        # slides/exercise: sense, then move. Use "move_then_sense" if the question says so
# =====================================================================================


def sense(p, z):
    likelihood = np.array([p_hit if cell == z else p_miss for cell in world])  # p(z | x) for every cell
    unnormalised = p * likelihood                                              # prior × likelihood
    evidence = unnormalised.sum()                                              # p(z) = sum over cells
    return unnormalised / evidence, likelihood, evidence


def move(p, U):
    shifted = np.roll(p, U)                       # exact move: cell i -> cell i+U (wraps around)
    if CYCLIC:
        return ndimage.convolve1d(shifted, kernel, mode="wrap")   # spread by the motion uncertainty
    return ndimage.convolve1d(shifted, kernel, mode="constant")   # walls: probability falling off is lost (renormalise if asked)


for k, (z, U) in enumerate(zip(measurements, motions)):
    steps = [("sense", z), ("move", U)] if ORDER == "sense_then_move" else [("move", U), ("sense", z)]
    for what, arg in steps:
        if what == "sense":
            p, lik, ev = sense(p, arg)
            print(f"step {k}: sense '{arg}'  likelihood={lik}  evidence p(z)={ev:.4f}  posterior={p}")
        else:
            p = move(p, arg)
            print(f"step {k}: move {arg:+d}      belief={p}")

print("final belief:", p, " sum =", p.sum())
print("most likely cell (0-based):", int(np.argmax(p)), " probability:", round(float(p.max()), 4))
# HOW TO READ: entry i = probability the robot is in cell i. It always sums to 1.
