"""Capsule separation and a sampled barrier under affine endpoint motion."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Capsule:
    points: np.ndarray
    radius: float
    velocity_maps: np.ndarray | None = None


def closest_points(a,b,c,d):
    a,b,c,d=[np.asarray(x,dtype=float) for x in (a,b,c,d)]
    u,v,w=b-a,d-c,a-c
    aa,bb,cc=float(u@u),float(u@v),float(v@v)
    dd,ee=float(u@w),float(v@w)
    if aa<1e-15 and cc<1e-15:return a.copy(),c.copy()
    if aa<1e-15:s,t=0.,np.clip(ee/cc,0,1)
    elif cc<1e-15:s,t=np.clip(-dd/aa,0,1),0.
    else:
        denominator=aa*cc-bb*bb
        s=np.clip((bb*ee-cc*dd)/denominator,0,1) if denominator>1e-15 else 0.
        t=(bb*s+ee)/cc
        if t<0:s,t=np.clip(-dd/aa,0,1),0.
        elif t>1:s,t=np.clip((bb-dd)/aa,0,1),1.
    return a+s*u,c+t*v


def capsule_distance(first,second):
    a,b=closest_points(*first.points,*second.points)
    return float(np.linalg.norm(a-b)-first.radius-second.radius)


def separation_constraints(robot,human,dt=.05,minimum=.04,human_speed=.25,error_bound=.003):
    rows,bounds=[],[]
    distance=float('inf')
    for first in robot:
        for second in human:
            a,b=closest_points(*first.points,*second.points)
            length=float(np.linalg.norm(a-b))
            distance=min(distance,length-first.radius-second.radius)
            if length<1e-12:
                rows.append(np.zeros(3));bounds.append(1.)
                continue
            normal=(a-b)/length
            required=first.radius+second.radius+minimum+error_bound
            human_projection=max(second.points@normal)
            for endpoint,mapping in zip(first.points,first.velocity_maps,strict=True):
                row=dt*normal@mapping
                bound=required+dt*human_speed-(endpoint@normal-human_projection)
                if bound> -np.abs(row).sum():
                    rows.append(row);bounds.append(bound)
    return np.asarray(rows).reshape(-1,3),np.asarray(bounds),distance


def project_command_reference(nominal,matrix,bound,tolerance=1e-9,iterations=2000):
    nominal=np.asarray(nominal,dtype=float)
    matrix=np.vstack([matrix,np.eye(3),-np.eye(3)])
    bound=np.r_[bound,[-1.]*6]
    norms=np.linalg.norm(matrix,axis=1)
    if np.any((norms<1e-12)&(bound>tolerance)):
        return np.zeros(3),False
    keep=norms>=1e-12
    matrix=matrix[keep]/norms[keep,None];bound=bound[keep]/norms[keep]
    command=nominal.copy();multipliers=np.zeros(len(bound))
    for _ in range(iterations):
        largest=0.
        for i,row in enumerate(matrix):
            value=max(0.,multipliers[i]+bound[i]-row@command)
            change=value-multipliers[i]
            command+=change*row;multipliers[i]=value
            largest=max(largest,abs(change))
        if largest<tolerance and np.min(matrix@command-bound)>=-tolerance:
            return command,True
    return np.zeros(3),False


def project_command(nominal,matrix,bound):
    from scipy import sparse
    import osqp
    nominal=np.asarray(nominal,dtype=float)
    matrix=np.vstack([matrix,np.eye(3),-np.eye(3)])
    bound=np.r_[bound,[-1.]*6]
    if np.any(bound>np.abs(matrix).sum(axis=1)+1e-10):return np.zeros(3),False
    norms=np.linalg.norm(matrix,axis=1);keep=norms>1e-12
    matrix=matrix[keep]/norms[keep,None];bound=bound[keep]/norms[keep]
    if np.all(matrix@nominal>=bound):return nominal.copy(),True
    solver=osqp.OSQP()
    solver.setup(P=sparse.eye(3,format='csc'),q=-nominal,A=sparse.csc_matrix(matrix),
                 l=bound+1e-8,u=np.full(len(bound),np.inf),verbose=False,
                 eps_abs=1e-9,eps_rel=1e-9,max_iter=4000,polishing=False,
                 adaptive_rho=True,adaptive_rho_interval=50)
    result=solver.solve(raise_error=False)
    if result.info.status_val not in {1,2} or result.x is None or np.min(matrix@result.x-bound)<-1e-9:
        return np.zeros(3),False
    return result.x,True


def scale_command(nominal, matrix, bound, tolerance=1e-10):
    """Maximize a scalar speed along the nominal direction."""
    nominal = np.asarray(nominal, dtype=float)
    matrix = np.asarray(matrix, dtype=float).reshape(-1, 3)
    bound = np.asarray(bound, dtype=float)
    if nominal.shape != (3,) or bound.shape != (len(matrix),):
        raise ValueError("Separation constraints have incompatible shapes.")
    if not all(np.isfinite(x).all() for x in (nominal, matrix, bound)):
        raise ValueError("Separation constraints must be finite.")
    projections = matrix @ nominal
    lower, upper = 0., 1.
    for coefficient, required in zip(projections, bound, strict=True):
        if abs(coefficient) <= 1e-15:
            if required > tolerance:
                return np.zeros(3), False
        elif coefficient > 0:
            lower = max(lower, required / coefficient)
        else:
            upper = min(upper, required / coefficient)
    if lower > upper + tolerance or upper < -tolerance or lower > 1 + tolerance:
        return np.zeros(3), False
    command = nominal * np.clip(upper, 0, 1)
    feasible = bool(np.all(matrix @ command >= bound - tolerance))
    return (command if feasible else np.zeros(3)), feasible


def filter_command(nominal,robot,human,mode='barrier',dt=.05,minimum=.04,human_speed=.25,error_bound=.01,prediction_seconds=.5,critical_distance=.01):
    matrix,bound,distance=separation_constraints(robot,human,max(dt,prediction_seconds),minimum,human_speed,error_bound)
    nominal=np.clip(np.asarray(nominal,dtype=float),-1,1)
    feasible=True
    emergency=False
    if mode=='none':command=nominal
    elif mode=='classic':
        scale=np.clip((distance-minimum-dt*human_speed-error_bound)/.15,0,1)
        command=nominal*scale
    elif mode=='barrier':command,feasible=project_command(nominal,matrix,bound)
    elif mode=='path':
        if not 0 <= critical_distance < minimum:
            raise ValueError('Emergency distance must be below protected distance.')
        emergency=distance<critical_distance
        if emergency:command,feasible=project_command(nominal,matrix,bound)
        else:command,feasible=scale_command(nominal,matrix,bound)
    else:raise ValueError('Unknown separation filter.')
    scale=float(np.linalg.norm(command)/max(np.linalg.norm(nominal),1e-12))
    return command,{'minimum_distance':distance,'feasible':feasible,
                    'initially_safe':distance>=minimum+error_bound,'speed_scale':scale,
                    'prediction_certified':mode in {'barrier','path'} and feasible and distance>=minimum+error_bound,
                    'emergency_retreat':emergency}
