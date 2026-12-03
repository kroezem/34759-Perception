"""Weighted, anchored 1D SLAM and scalar Gauss–Newton."""
import numpy as np


def solve_graph(n,edges):
    A=[]; b=[]
    # Each edge constrains x_j-x_i=z. Divide both design row and measured displacement by sigma
    # to give more precise edges greater weight.
    for i,j,z,sigma in edges:
        if sigma <= 0 or i==j:
            raise ValueError("Edges need distinct nodes and positive sigma.")
        row = np.zeros(n); row[i]=-1;row[j]=1
        A.append(row[1:]/sigma)  # x0 fixed at 0 to remove global gauge
        b.append(z/sigma)
    A,b=np.array(A),np.array(b)
    # The first pose is anchored to remove the translation gauge. Rank below n-1 means at least
    # one relative direction is still unconstrained.
    x,_,rank,_=np.linalg.lstsq(A,b,rcond=None)
    if rank<n-1:
        raise ValueError("Graph has disconnected/unconstrained states.")
    return np.r_[0,x], A@x-b


def gauss_newton(x, residual, jacobian, damping=0., steps=14):
    for _ in range(steps):
        # Linearize r(x+delta) ≈ r+J delta; the minus sign moves downhill. Damping adds a
        # diagonal that regularizes the step when needed.
        r,J=residual(x),jacobian(x)
        delta=np.linalg.solve(J.T@J+damping*np.eye(len(x)), -J.T@r)
        x=x+delta
        if np.linalg.norm(delta)<1e-10: break
    return x


def run():
    odom=[(0,1,1.05,.15),(1,2,1.04,.15),(2,3,1.07,.15)]
    # A precise loop closure pulls the trajectory back toward the independently measured
    # displacement; successive odometry edges can accumulate drift.
    loop=(0,3,3.,.03)
    base,_=solve_graph(4,odom)
    corrected,res=solve_graph(4,[*odom,loop])
    print("Odometry only:",base.round(4),"with loop:",corrected.round(4))
    print("Whitened residuals:",res.round(4))
    assert abs(corrected[-1]-3)<.01 and base[-1]>3.1
    # This separate scalar nonlinear example has roots ±2; the positive starting point converges
    # to +2.
    f=lambda x:np.array([x[0]**2-4])
    J=lambda x:np.array([[2*x[0]]])
    x=gauss_newton(np.array([3.]),f,J)
    print("Gauss–Newton zero-residual solution:",x.round(5))
    assert np.allclose(x,[2.])


if __name__=="__main__":
    run()
