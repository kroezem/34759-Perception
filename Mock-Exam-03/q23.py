import numpy as np

rng = np.random.default_rng(541)
p = np.array([
    [0.7, -0.5, 1.2],
    [1.0, 0.3, -0.6],
    [2.4, 1.8, 0.4],
    [3.1, -0.8, 2.2],
    [0.2, 1.5, 1.2],
    [-0.7, -1.2, 0.5],
    [2.9, 0.5, -0.7],
    [1.4, -0.9, -1.1],
])
q = np.array([
    [1.625, -0.546, 1.227],
    [0.911, -0.076, -0.573],
    [1.363, 2.107, -0.083],
    [3.901, 0.737, 1.391],
    [0.067, 0.794, 1.390],
    [0.782, -2.024, 1.021],
    [2.220, 1.122, -1.286],
    [1.790, -0.921, -1.176],
])
q += rng.normal(0.0, 0.025, size=q.shape)
probe = np.array([1.2, -0.8, 0.6])



q_mean = np.mean(q, axis=0)
p_mean = np.mean(p, axis=0)

print(q_mean, p_mean)

qc = q-q_mean
pc = p-p_mean


U, _, Vt = np.linalg.svd(qc.T @ pc)

R = U @ Vt

t = q.mean(axis=0) - R @ p.mean(axis=0)

out = R @ probe + t

print(out)