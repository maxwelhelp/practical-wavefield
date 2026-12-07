"""Differentiable causal RF field and its calibrated mixing conductances."""
import torch
from torch import nn
import torch.nn.functional as F

INPUT_TAPS = 13
OUTPUT_TAPS = 9
MODES = 8
DELAYS = (0, 0, 1, 1, 2, 3, 4, 6)
WARMUP = INPUT_TAPS + OUTPUT_TAPS + max(DELAYS) - 2


def complex_parameter(r, i):
    return nn.Parameter(torch.stack((r, i), dim=-1))


def delay_bank(wave, taps):
    """Features in order x(t), x(t-1), ... with zero initial state."""
    return F.pad(wave, (taps-1,0)).unfold(-1,taps,1).flip(-1)


def pole_filters(radius, phase, taps):
    age = torch.arange(taps,device=radius.device,dtype=radius.dtype)
    radius = .04+.91*torch.sigmoid(radius)
    return (1-radius[:,None]) * torch.exp(
        (radius.log()[:,None]+1j*phase[:,None])*age)


class WaveField(nn.Module):
    """The learned mixing acts before a second propagation stage."""
    def __init__(self,modes=MODES):
        super().__init__()
        if modes<3:
            raise ValueError('three modes are needed for local mixing')
        m = modes
        self.input_radius = nn.Parameter(torch.linspace(-1.6,.8,m))
        self.input_phase = nn.Parameter(torch.linspace(-1.2,1.2,m))
        self.return_radius = nn.Parameter(torch.linspace(-1.8,.7,m))
        self.return_phase = nn.Parameter(torch.linspace(-.9,.9,m))
        self.input_mix = complex_parameter(.13*torch.ones(m), torch.zeros(m))
        self.return_mix = complex_parameter(.13*torch.ones(m), torch.zeros(m))
        direct = torch.zeros(8)
        direct[0]=.86
        self.direct = complex_parameter(direct,torch.zeros_like(direct))
        # Each mode receives a local envelope from itself and its two neighbors.
        self.register_buffer('neighbors',torch.stack(
            (torch.arange(m),(torch.arange(m)-1)%m,(torch.arange(m)+1)%m),dim=-1))
        self.register_buffer('delays',torch.tensor([DELAYS[i%len(DELAYS)] for i in range(m)]))
        local = torch.randn(m,3,2,2)*.014*(MODES/m)**.5
        local[:,0,0,0]-=.10*MODES/m
        self.coupling=nn.Parameter(local)

    def carriers(self,wave,instantaneous=False):
        incoming = delay_bank(wave,INPUT_TAPS+max(DELAYS))
        selectors = self.delays[:,None]+torch.arange(INPUT_TAPS,device=wave.device)[None,:]
        delayed = incoming[...,selectors].permute(0,2,1,3)
        carrier = delayed[...,0]
        if instantaneous:
            return carrier
        kernel = pole_filters(self.input_radius,self.input_phase,INPUT_TAPS)
        return carrier+torch.einsum('bmti,mi->bmt',delayed,kernel)*torch.view_as_complex(self.input_mix)[None,:,None]

    def mixing_basis(self,state):
        energy = (state.real.square()+state.imag.square())[:,self.neighbors,:].transpose(2,3)
        bounded = energy/(1+energy)
        return torch.stack((bounded,bounded.square()),dim=-1).to(state.dtype)

    def propagate(self,source):
        returned=pole_filters(self.return_radius,self.return_phase,OUTPUT_TAPS)
        factor=torch.view_as_complex(self.return_mix)[None,:,None]
        return source+torch.einsum('bmti,mi->bmt',delay_bank(source,OUTPUT_TAPS),returned)*factor

    def forward(self, wave, *, mute=False, instantaneous=False, field_only=False):
        state=self.carriers(wave,instantaneous)
        linear = delay_bank(wave,len(self.direct)) @ torch.view_as_complex(self.direct)
        if mute:
            source=torch.zeros_like(state)
        else:
            source=state*torch.einsum('bmtkp,mkp->bmt',self.mixing_basis(state),torch.view_as_complex(self.coupling))
        propagated=source if instantaneous else self.propagate(source)
        if field_only:
            return state, propagated
        return linear+propagated.sum(dim=1)

    def port_design(self,wave):
        state=self.carriers(wave)
        basis=self.mixing_basis(state)*state[...,None,None]
        slots=basis.reshape(*basis.shape[:3],-1).transpose(2,3)
        delayed=delay_bank(slots,OUTPUT_TAPS)
        returned=pole_filters(self.return_radius,self.return_phase,OUTPUT_TAPS)
        propagated=slots+torch.einsum('bmkti,mi->bmkt',delayed,returned)*torch.view_as_complex(
            self.return_mix)[None,:,None,None]
        features=propagated.permute(0,3,1,2).reshape(wave.shape[0],wave.shape[1],-1)
        return torch.cat((delay_bank(wave,len(self.direct)),features),dim=-1)


class SmallGRU(nn.Module):
    """Ordinary digital comparator with a similar parameter budget."""
    def __init__(self, width=5):
        super().__init__()
        self.state=nn.GRU(2,width,batch_first=True)
        self.sensor=nn.Linear(width,2)
        self.direct=complex_parameter(torch.ones(1)*.86,torch.zeros(1))

    def forward(self,wave):
        state,_=self.state(torch.view_as_real(wave))
        answer=torch.view_as_complex(self.sensor(state).contiguous())
        return answer+wave*torch.view_as_complex(self.direct)


def parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
