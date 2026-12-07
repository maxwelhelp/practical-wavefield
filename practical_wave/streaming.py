"""Compiled streaming recurrence for the same wave field and polynomial baseline."""
from dataclasses import dataclass

import numpy as np
from numba import njit

from .dynamics import RESONATOR_THRESHOLD, local_update, resonator, rf_drive
from .model import INPUT_TAPS, OUTPUT_TAPS


@dataclass(frozen=True)
class FieldDynamics:
    iir: bool = False
    radius: float | None = None
    bistable: bool = False
    plastic: bool = False

    def __post_init__(self):
        if self.radius is not None and not 0. < self.radius <= .999:
            raise ValueError("expected a pole radius in (0, .999]")


@njit
def waves(x, ring, nonlinear_ring, p, q, carry, returning, direct, coupling,
          delays, sources, active, position, iir, bistable, plastic,
          state, activation, trace, adjustment, propagated):
    result=np.empty(len(x),np.complex64)
    modes=len(carry)
    envelopes=np.zeros(modes,np.float32)
    index_mask=len(ring)-1
    out_mask=nonlinear_ring.shape[1]-1
    mixed=0
    switches=0
    for t in range(len(x)):
        now=position+t
        ring[now&index_mask]=x[t]
        for mode in sources:
            delay=delays[mode]
            live=ring[(now-delay)&index_mask]
            carry[mode]=p[mode,0]*carry[mode]+p[mode,1]*live
            if not iir:
                expired=ring[(now-delay-INPUT_TAPS)&index_mask]
                carry[mode]-=p[mode,2]*expired
            state[mode]=live+p[mode,3]*carry[mode]
            power=state[mode].real**2+state[mode].imag**2
            envelopes[mode]=power/(1+power)
        sensor=0j
        for tap in range(len(direct)):
            sensor+=direct[tap]*ring[(now-tap)&index_mask]
        for mode in active:
            enabled=True
            if bistable and mode%2==1:
                was_enabled=activation[mode]>=RESONATOR_THRESHOLD
                activation[mode]=resonator(activation[mode],rf_drive(envelopes[mode]),True)
                enabled=activation[mode]>=RESONATOR_THRESHOLD
                switches+=was_enabled!=enabled
            modulation=0j
            if enabled or plastic:
                for k in range(3):
                    neighbor=mode+(k==2)-(k==1)
                    if neighbor<0:
                        neighbor+=modes
                    elif neighbor>=modes:
                        neighbor-=modes
                    amplitude=envelopes[neighbor]
                    if enabled:
                        contribution=amplitude*(coupling[mode,k,0]+amplitude*coupling[mode,k,1])
                        if plastic:
                            contribution*=1.+adjustment[mode,k]
                        modulation+=contribution
                    if plastic:
                        # Normalized power of the local mixing product after
                        # dynamic gain, before the fixed complex calibration.
                        transmitted=amplitude*(1.+adjustment[mode,k])
                        flow=min(1.,envelopes[mode]*transmitted**2) if enabled else 0.
                        trace[mode,k]=local_update(trace[mode,k],flow,.96,.04)
                        adjustment[mode,k]=local_update(adjustment[mode,k],trace[mode,k],.998,.0005)
            mixed+=enabled
            source=state[mode]*modulation
            returning[mode]=q[mode,0]*returning[mode]+q[mode,1]*source
            if not iir:
                last=nonlinear_ring[mode,(now-OUTPUT_TAPS)&out_mask]
                nonlinear_ring[mode,now&out_mask]=source
                returning[mode]-=q[mode,2]*last
            propagated[mode]=source+q[mode,3]*returning[mode]
            sensor+=propagated[mode]
        result[t]=sensor
    return result,mixed,switches


def ports(radius,phase,mix,length,override=None):
    def cpu(tensor):
        return tensor.detach().cpu().numpy()
    radius=.04+.91/(1+np.exp(-cpu(radius)))
    if override is not None:
        radius.fill(override)
    pole=radius*np.exp(1j*cpu(phase))
    m=cpu(mix)
    return np.ascontiguousarray(np.column_stack((pole,1-radius,(1-radius)*pole**length,
                                                    m[:,0]+1j*m[:,1])),dtype=np.complex64)


class FieldRunner:
    """Hold only delay buffers and complex modal state between input blocks."""
    def __init__(self,model,dynamics=FieldDynamics()):
        self.dynamics=dynamics
        self.i=ports(model.input_radius,model.input_phase,model.input_mix,INPUT_TAPS,dynamics.radius)
        self.o=ports(model.return_radius,model.return_phase,model.return_mix,OUTPUT_TAPS,dynamics.radius)
        self.delays=model.delays.detach().cpu().numpy()
        modes=len(self.delays)
        def complex_weights(parameter):
            x=parameter.detach().cpu().numpy()
            return np.ascontiguousarray(x[...,0]+1j*x[...,1],dtype=np.complex64)
        self.direct=complex_weights(model.direct)
        self.coupling=complex_weights(model.coupling)
        self.active=np.flatnonzero(np.any(self.coupling!=0.,axis=(1,2)))
        indices=np.nonzero(np.any(self.coupling[self.active]!=0.,axis=2))
        branches=self.active[indices[0]]
        raw=(branches+(indices[1]==2).astype(int)-(indices[1]==1).astype(int))%modes
        self.sources=np.union1d(self.active,raw)
        modal_ports=len(self.sources)+len(self.active)
        pole_parameters=4*modal_ports if dynamics.radius is None else 3*modal_ports+int(modal_ports>0)
        self.effective_parameters=2*len(self.direct)+pole_parameters+2*int(np.count_nonzero(self.coupling))
        taps=len(self.direct)
        oldest=max(taps-1,int(self.delays.max())+(0 if dynamics.iir else INPUT_TAPS))
        self.ring=np.zeros(1<<oldest.bit_length(),np.complex64)
        self.nonlinear=np.zeros((modes,1 if dynamics.iir else 1<<OUTPUT_TAPS.bit_length()),np.complex64)
        self.carry=np.zeros(modes,np.complex64)
        self.returning=np.zeros_like(self.carry)
        self.carrier=np.zeros_like(self.carry)
        self.propagated=np.zeros_like(self.carry)
        self.activation=np.zeros(modes if dynamics.bistable else 0)
        self.flux_trace=np.zeros((modes if dynamics.plastic else 0,3))
        self.adjustment=np.zeros_like(self.flux_trace)
        self._state=(self.ring,self.nonlinear,self.carry,self.returning,self.carrier,
                     self.propagated,self.activation,self.flux_trace,self.adjustment)
        self.position=0
        self.mixed_branches=0
        self.gate_switches=0

    @property
    def state_bytes(self):
        return sum(state.nbytes for state in self._state)

    def reset(self):
        for state in self._state:
            state.fill(0.)
        self.position=0
        self.mixed_branches=0
        self.gate_switches=0

    def run(self,wave):
        samples=np.ascontiguousarray(wave,dtype=np.complex64)
        if samples.ndim!=1:
            raise ValueError("expected a one-dimensional complex waveform")
        d=self.dynamics
        result,mixed,switches=waves(samples,self.ring,self.nonlinear,self.i,self.o,self.carry,
                           self.returning,self.direct,self.coupling,self.delays,self.sources,
                           self.active,self.position,d.iir,d.bistable,d.plastic,self.carrier,
                           self.activation,self.flux_trace,self.adjustment,self.propagated)
        self.position+=len(wave)
        self.mixed_branches+=mixed
        self.gate_switches+=switches
        return result


@njit(cache=True)
def _polynomial(x,weights,taps,degree,spread):
    y=np.empty(len(x),np.complex64)
    lag=np.empty(taps,np.complex64)
    energy=np.empty(taps,np.float32)
    base_power=np.empty(taps,np.float32)
    for t in range(len(x)):
        total=0j
        cursor=0
        for i in range(taps):
            lag[i]=x[t-i] if t>=i else 0j
            energy[i]=1
            base_power[i]=lag[i].real**2+lag[i].imag**2
            total+=weights[cursor]*lag[i]
            cursor+=1
        for exponent in range(degree):
            for i in range(taps):
                energy[i]*=base_power[i]
                total+=weights[cursor]*lag[i]*energy[i]
                cursor+=1
            for offset in range(1,min(spread+1,taps)):
                for i in range(taps-offset):
                    total+=weights[cursor]*lag[i+offset]*energy[i]
                    cursor+=1
                for i in range(taps-offset):
                    total+=weights[cursor]*lag[i]*energy[i+offset]
                    cursor+=1
        y[t]=total
    return y


def polynomial_fast(x,w,config):
    return _polynomial(np.ascontiguousarray(x,dtype=np.complex64),
                        np.ascontiguousarray(w,dtype=np.complex64),*config)
