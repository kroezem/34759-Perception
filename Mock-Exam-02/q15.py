import numpy as np


m = np.array([0.1, 0.8, 0.1])
p = np.array([0.2, 0.1, 0.6, 0.1])

print(np.roll(p, -1)[0:3])

p0 = sum(np.roll(p, 0)[0:3] * m)
p1 = sum(np.roll(p, -1)[0:3] * m)
p2 = sum(np.roll(p, -2)[0:3] * m)
p3 = sum(np.roll(p, -3)[0:3] * m)

print(f"p0={p0:.3f}, p1={p1:.3f}, p2={p2:.3f}, p3={p3:.3f}")