"""Histogram localization, scalar fusion, and missed-observation tracking."""
import numpy as np


def normalize(p):
    norm=p.sum()
    # Bayes yields unnormalized mass; zero mass means this observation is impossible under the
    # current model, so do not divide by zero.
    if not norm>0:
        raise ValueError("Observation has zero probability under this model.")
    return p/norm


def histogram_predict(p,shift,errors):
    # Mix all outcome shifts using their probabilities. np.roll models a cyclic map, not walls
    # or clipped boundaries.
    return normalize(sum(prob*np.roll(p,shift+error) for error,prob in errors.items()))


def histogram_update(p,likelihood):
    # Multiply each prior bin by its measurement likelihood, then renormalize; likelihood need
    # not already sum to one over states.
    return normalize(p*np.asarray(likelihood))


def fuse_scalar(mu,P,z,R):
    # For a direct scalar measurement, the Kalman gain weights how far to move the mean toward
    # z. P and R are variances, not standard deviations.
    K=P/(P+R)
    return mu+K*(z-mu),(1-K)*P


def predict(x,P,F,Q):
    # Propagate covariance on both sides by the transition map and add process noise to express
    # uncertainty that accrues between measurements.
    return F@x,F@P@F.T+Q


def correct(x,P,z,H,R):
    # The innovation is measurement minus prediction. Solve for the gain instead of inverting S
    # explicitly; the Joseph form preserves covariance symmetry more faithfully.
    innovation=z-H@x
    S=H@P@H.T+R
    K=np.linalg.solve(S,(P@H.T).T).T
    A=np.eye(len(x))-K@H
    return x+K@innovation,A@P@A.T+K@R@K.T  # Joseph form


def matrices(dt,jerk_psd=.02):
    # State [px, py, vx, vy, ax, ay]; white jerk integrated over dt.
    B=np.array([[1,dt,.5*dt**2],[0,1,dt],[0,0,1]])
    G=np.array([[dt**5/20,dt**4/8,dt**3/6],[dt**4/8,dt**3/3,dt**2/2],
                [dt**3/6,dt**2/2,dt]])
    # Repeat the one-axis dynamics/noise on x and y. H keeps only the two measured positions,
    # not velocity or acceleration.
    return np.kron(B,np.eye(2)),jerk_psd*np.kron(G,np.eye(2)),np.eye(6)[:2]


def run():
    p=histogram_update(np.full(5,.2),[.8,.2,.2,.8,.2])
    print("Histogram posterior:",p.round(4))
    moved=histogram_predict(p,1,{-1:.1,0:.8,1:.1})
    assert np.isclose(moved.sum(),1)
    print("Gaussian update:",fuse_scalar(0.,4.,5.,1.))
    assert np.allclose(fuse_scalar(0.,4.,5.,1.),[4.0,.8])
    rng=np.random.default_rng(7)
    F,Q,H=matrices(.1)
    truth=np.array([0.,0.,1.2,-.8,.15,.25])
    x=np.zeros(6);P=np.eye(6)*10;R=np.eye(2)*.03**2
    for i in range(45):
        truth=F@truth
        x,P=predict(x,P,F,Q)
        # Simulate a missing observation: skip correction entirely in those frames rather
        # than telling the filter the target is at zero.
        if not 19<=i<=27:
            z=H@truth+rng.normal(0,.03,2)
            x,P=correct(x,P,z,H,R)
        if i in (18,27,44):
            print(f"Frame {i}: pos {x[:2].round(3)}, uncertainty diag {np.diag(P)[:2].round(4)}")
    assert np.linalg.norm(x[:2]-truth[:2])<.08
    assert np.linalg.eigvalsh(P).min()>0


if __name__=="__main__":
    run()
