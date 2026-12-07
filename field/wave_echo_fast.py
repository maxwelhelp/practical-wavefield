"""Compiled FP64 echo and forward path for arbitrary small Hamiltonian graphs."""
import numpy as np

from .wave_echo import DT, STEPS, echo, forward

try:
    from numba import njit
except ImportError:
    njit = None


def encode(order, modes):
    rows = [[edge, *(part*modes+i for part,i in cells), sign] for edge,cells,sign in order]
    return np.asarray(rows, dtype=np.int64).reshape(-1,5)


def rotate_inplace(state, c, s, direction):
    for idx in range(len(c)):
        q,p=state[idx],state[idx+len(c)]
        sine=direction*s[idx]
        state[idx]=c[idx]*q+sine*p
        state[idx+len(c)]=c[idx]*p-sine*q


def step(state, tangent, gain, c, s, sequence, reverse, correction, momentum):
    direction=-1 if reverse else 1
    modes=len(c)
    rotate_inplace(state,c,s,direction)
    if reverse:
        rotate_inplace(tangent,c,s,direction)
    for row in sequence:
        edge,i,j,k,sign=row
        h=sign*direction*DT/2
        a,b,d=state[i],state[j],state[k]
        i2,j2,k2=(i+modes)%(2*modes),(j+modes)%(2*modes),(k+modes)%(2*modes)
        ai,bi,di=(h if i>=modes else -h)*gain[edge],(h if j>=modes else -h)*gain[edge],(h if k>=modes else -h)*gain[edge]
        if reverse:
            da,db,dd=tangent[i],tangent[j],tangent[k]
            momentum[edge]-=correction*h*(da*b*d+a*db*d+a*b*dd)
            tangent[i2]+=ai*(db*d+b*dd)
            tangent[j2]+=bi*(da*d+a*dd)
            tangent[k2]+=di*(da*b+a*db)
        state[i2]+=ai*b*d
        state[j2]+=bi*a*d
        state[k2]+=di*a*b
    rotate_inplace(state,c,s,direction)
    if reverse:
        rotate_inplace(tangent,c,s,direction)


def integrate(start,target,gain,c,s,order,contract,observed,derivative):
    result=start.copy()
    gradient=np.zeros(len(gain))
    modes=len(c)
    for sample in range(len(start)):
        state=result[sample]
        tangent=np.zeros(2*modes)
        for _ in range(STEPS):
            step(state,tangent,gain,c,s,order,False,1.,gradient)
            state *= contract
        if derivative:
            for index in observed:
                tangent[index]=-2*(state[index+modes]-target[sample,index+modes])
                tangent[index+modes]=2*(state[index]-target[sample,index])
            correction=1.
            for _ in range(STEPS):
                correction*=contract**2
                state/=contract
                tangent/=contract
                step(state,tangent,gain,c,s,order,True,correction,gradient)
    return result,gradient/max(1,len(start))


if njit is not None:
    rotate_inplace=njit(cache=True)(rotate_inplace)
    step=njit(cache=True)(step)
    integrate=njit(cache=True)(integrate)


class FastField:
    def __init__(self, frequency, order):
        self.frequency=np.asarray(frequency)
        self.order=order
        self.cos=np.cos(self.frequency*DT/2)
        self.sin=np.sin(self.frequency*DT/2)
        self.plan=encode(order,len(self.frequency))

    def gradient(self, start, y, weights, decay, observed):
        if njit is None:
            return echo(start,y,weights,self.frequency,self.order,decay,'compensated',observed)[0]
        _,g=integrate(start.reshape(len(start),-1),y.reshape(len(y),-1),weights,
                      self.cos,self.sin,self.plan,np.exp(-decay*DT),np.asarray(observed),True)
        return g

    def emit(self, start, weights, decay):
        if njit is None:
            return forward(start,weights,self.frequency,self.order,decay)
        x=start.reshape(len(start),-1)
        result,_=integrate(x,x,weights,self.cos,self.sin,self.plan,np.exp(-decay*DT),
                           np.empty(0,dtype=np.int64),False)
        return result.reshape(start.shape)


def taped_grad(start,target,gain,c,s,order,contract,observed):
    """Exact discrete backprop with an activation tape, independent of echo."""
    modes=len(c)
    gradient=np.zeros(len(gain))
    for sample in range(len(start)):
        state=start[sample].copy()
        tape=np.empty((STEPS,len(order),3))
        for tick in range(STEPS):
            rotate_inplace(state,c,s,1)
            for ix in range(len(order)):
                edge,i,j,k,sign=order[ix]
                a,b,d=state[i],state[j],state[k]
                tape[tick,ix,0],tape[tick,ix,1],tape[tick,ix,2]=a,b,d
                h=sign*DT/2*gain[edge]
                state[(i+modes)%(2*modes)]+=(h if i>=modes else -h)*b*d
                state[(j+modes)%(2*modes)]+=(h if j>=modes else -h)*a*d
                state[(k+modes)%(2*modes)]+=(h if k>=modes else -h)*a*b
            rotate_inplace(state,c,s,1)
            state*=contract
        delta=np.zeros(2*modes)
        for i in observed:
            delta[i]=2*(state[i]-target[sample,i])
            delta[i+modes]=2*(state[i+modes]-target[sample,i+modes])
        for tick in range(STEPS-1,-1,-1):
            delta*=contract
            rotate_inplace(delta,c,s,-1)
            for ix in range(len(order)-1,-1,-1):
                edge,i,j,k,sign=order[ix]
                a,b,d=tape[tick,ix]
                h=sign*DT/2
                li=(h if i>=modes else -h)*delta[(i+modes)%(2*modes)]
                lj=(h if j>=modes else -h)*delta[(j+modes)%(2*modes)]
                lk=(h if k>=modes else -h)*delta[(k+modes)%(2*modes)]
                gradient[edge]+=li*b*d+lj*a*d+lk*a*b
                delta[i]+=gain[edge]*(lj*d+lk*b)
                delta[j]+=gain[edge]*(li*d+lk*a)
                delta[k]+=gain[edge]*(li*b+lj*a)
            rotate_inplace(delta,c,s,-1)
    return gradient/len(start)


if njit is not None:
    taped_grad=njit(cache=True)(taped_grad)


def backprop_gradient(model,x,y,weights,decay,observed):
    if njit is None:
        from .wave_echo import chain_rule
        return chain_rule(x,y,weights,model.frequency,model.order,decay,observed)[0]
    return taped_grad(x.reshape(len(x),-1),y.reshape(len(y),-1),weights,model.cos,model.sin,
                      model.plan,np.exp(-decay*DT),np.asarray(observed))
