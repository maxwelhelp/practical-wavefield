"""Bounded updates to the existing synapses with separate transfer and retention gates."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Decision:
    delta: np.ndarray
    accepted: bool
    shift_gain: float
    old_damage: float


def mse(design,weights,target):
    return float(np.mean(abs(design @ weights-target)**2))


def guarded_delta(base,training,validation,confirmation,old, *, penalty=.005,
                  relative_budget=.25, old_limit=.02, improvement=.05):
    """Return a conductance change. No sample database is used in prediction.

    Training estimates a residual fit. Validation chooses the update strength.
    Confirmation and each protected old bank are evaluated with weights frozen.
    """
    x,y=training
    flat=np.asarray(base,dtype=complex).copy()
    residual=y-x@flat
    gram=x.conj().T@x
    delta=np.linalg.solve(gram+penalty*len(x)*np.eye(x.shape[1]),x.conj().T@residual)
    allowed=relative_budget*max(1e-10,np.linalg.norm(flat))
    delta*=min(1.,allowed/max(1e-15,np.linalg.norm(delta)))
    old_reference=[max(1e-8,mse(a,flat,b)) for a,b in old]
    def old_damage(weights):
        return max((mse(a,weights,b)/baseline-1 for (a,b),baseline in zip(old,old_reference)),default=0.)
    va,vy=validation
    candidates=[]
    for multiplier in (1.,.50,.25,.125):
        suggestion=flat+multiplier*delta
        if old_damage(suggestion)<=old_limit:
            candidates.append((mse(va,suggestion,vy),multiplier))
    if candidates:
        val,scale=min(candidates)
        suggestion=flat+scale*delta
        ca,cy=confirmation
        gain=1-mse(ca,suggestion,cy)/max(1e-8,mse(ca,flat,cy))
        if gain>=improvement and val<=mse(va,flat,vy)*(1-improvement):
            return Decision(scale*delta,True,float(gain),float(old_damage(suggestion)))
    return Decision(np.zeros_like(flat),False,0.,0.)
