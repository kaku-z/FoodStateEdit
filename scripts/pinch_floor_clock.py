"""Clamped monotone viewing clock, minimum integrated squared jerk in a quintic spline basis."""
from functools import lru_cache
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize,LinearConstraint


@lru_cache(None)
def clock_spline(waypoint,amount):
    assert 0.<waypoint<30. and 0.<amount<1.
    knots = np.r_[np.zeros(5),np.arange(0.,31.,2.),np.full(5,30.)]
    size = len(knots)-6
    basis = BSpline(knots,np.eye(size),5,extrapolate=False)
    # The square of a quintic spline's third derivative is quartic. Three
    # Gauss-Legendre points exactly integrate it within each knot interval.
    q,w = np.polynomial.legendre.leggauss(3)
    pts = (np.arange(1.,30.,2.)[:,None]+q).ravel()
    D = basis(pts,3)
    Q = 1000.*(D.T*np.tile(w,15))@D
    fixed = np.r_[np.zeros(size-3),np.ones(3)]
    B = np.eye(size)[:,3:-3]
    diff = np.diff(np.eye(size),axis=0)[2:-2]
    C = np.vstack([diff,basis(waypoint)])
    lb = np.r_[np.zeros(len(diff)),amount]-C@fixed
    con = LinearConstraint(C@B,lb,np.inf)
    def loss(x):
        p = fixed+B@x
        return .5*(p@Q@p),B.T@Q@p
    result = minimize(loss,np.linspace(.01,.99,size-6),jac=True,method='SLSQP',
                      constraints=con,options=dict(ftol=1.e-11,maxiter=600))
    assert result.success,result.message
    spline = BSpline(knots,fixed+B@result.x,5,extrapolate=False)
    u = np.linspace(0.,30.,1201)
    assert spline(waypoint)>=amount-1.e-8 and np.diff(spline(u)).min()>-1.e-10
    assert np.max(abs(spline([0.,30.])-[0.,1.]))<1.e-10
    assert all(np.max(abs(spline([0.,30.],k)))<1.e-10 for k in (1,2))
    return spline
