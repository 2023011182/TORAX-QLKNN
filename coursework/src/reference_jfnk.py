"""Inexact Newton direction from true residual probes; never accepts a state."""
from __future__ import annotations
import warnings
import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres


def direction(evaluate, z, f, B, *, relative_step=1e-4, restart=6, rtol=0.2, preconditioning="right"):
    """Return (approximate dz, diagnostics) for J_true(z) dz = -f.

    All arrays are in the caller's dimensionless z and residual coordinates.
    Finite differences use ||h*v||_2 = relative_step. B is an approximate
    Jacobian, used only as a preconditioner (right by default). One GMRES restart cycle is
    permitted. A finite direction with nonzero GMRES info can still be useful,
    but must be checked by an external true-residual/positivity line search.
    No state or reference solution is accepted or written by this helper.
    """
    z=np.asarray(z,dtype=np.float64)
    f=np.asarray(f,dtype=np.float64)
    B=np.asarray(B,dtype=np.float64)
    diagnostic={'method':'true_residual_JFNK','restart':int(restart),
        'max_cycles':1,'rtol':float(rtol),'relative_step':float(relative_step),
        'evaluation_count':0,'probes':[],'preconditioned_residual_history':[],
        'base_residual_l2':float(np.linalg.norm(f)),'preconditioning':preconditioning,
        'acceptance':'external true-residual line search required'}
    if z.ndim!=1 or f.shape!=z.shape or B.shape!=(z.size,z.size):
        raise ValueError('JFNK z, f, B dimensions do not agree')
    if not all(np.isfinite(a).all() for a in (z,f,B)):
        diagnostic['error']='nonfinite_input'
        return None,diagnostic
    if preconditioning not in ('left','right'):
        raise ValueError('preconditioning must be left or right')
    if relative_step<=0 or restart<1 or not 0<rtol<1:
        raise ValueError('Invalid finite difference or GMRES parameters')
    if np.linalg.norm(f)==0:
        diagnostic.update(gmres_info=0,direction_norm=0.0,finite_direction=True)
        return np.zeros_like(z),diagnostic
    diagnostic['preconditioner_condition']=float(np.linalg.cond(B))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',LinAlgWarning)
            lu,piv=lu_factor(B)
        def precondition(v):
            return lu_solve((lu,piv),v)
        diagnostic['preconditioner']='LU solve'
    except (np.linalg.LinAlgError,LinAlgWarning,ValueError):
        inverse=np.linalg.pinv(B,rcond=1e-10)
        def precondition(v):
            return inverse@v
        diagnostic['preconditioner']='SVD pseudoinverse rcond=1e-10'
    last_matvec={}
    def matvec(v):
        v=np.asarray(v,dtype=np.float64)
        norm_v=float(np.linalg.norm(v))
        if norm_v==0:return np.zeros_like(f)
        h=float(relative_step/norm_v)
        trial=z+h*v
        probe=np.asarray(evaluate(trial),dtype=np.float64)
        diagnostic['evaluation_count']+=1
        if probe.shape!=f.shape or not np.isfinite(probe).all():
            raise ValueError('true residual probe returned nonfinite/wrong shape')
        difference=probe-f
        jv=difference/h
        last_matvec.update(v=v.copy(),jv=jv.copy())
        diagnostic['probes'].append({
            'vector_norm':norm_v,'finite_difference_factor':h,
            'perturbation_norm':float(np.linalg.norm(trial-z)),
            'residual_difference_norm':float(np.linalg.norm(difference)),
            'jv_norm':float(np.linalg.norm(jv)),
            'base_dot_jv':float(np.dot(f,jv))})
        return jv
    operator=LinearOperator((z.size,z.size),matvec=matvec,dtype=np.float64)
    preconditioner=LinearOperator((z.size,z.size),matvec=precondition,dtype=np.float64)
    try:
        if preconditioning=='right':
            solve_operator=LinearOperator((z.size,z.size),
                matvec=lambda w:matvec(precondition(w)),dtype=np.float64)
            left_preconditioner=None
        else:
            solve_operator=operator
            left_preconditioner=preconditioner
        solution,info=gmres(solve_operator,-f,M=left_preconditioner,
            restart=min(int(restart),z.size),maxiter=1,rtol=rtol,atol=0.0,
            callback=lambda value:diagnostic['preconditioned_residual_history'].append(float(value)),
            callback_type='pr_norm')
        delta=precondition(solution) if preconditioning=='right' else solution
        diagnostic['history_norm']='true_residual' if preconditioning=='right' else 'left_preconditioned_residual'
        finite=bool(np.isfinite(delta).all())
        diagnostic.update(gmres_info=int(info),direction_norm=float(np.linalg.norm(delta)),
            direction_max_abs=float(np.max(np.abs(delta))),finite_direction=finite)
        if finite and last_matvec and np.array_equal(last_matvec["v"],delta):
            final_jv=last_matvec["jv"]
            diagnostic["estimated_linear_residual_l2"]=float(np.linalg.norm(final_jv+f))
            diagnostic["estimated_merit_directional_derivative"]=float(np.dot(f,final_jv))
        if not finite:return None,diagnostic
        return delta,diagnostic
    except Exception as exc:
        diagnostic.update(error=f'{type(exc).__name__}: {str(exc)[:300]}',finite_direction=False)
        return None,diagnostic
