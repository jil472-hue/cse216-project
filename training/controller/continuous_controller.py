"""Continuous rolling-history pilot; no categorical gate and no per-token sigmoid."""
import json,os
from pathlib import Path
import numpy as np
import torch
from talker_step_hooks import TalkerStepController as AuditedController

def signed_norm_edit(current,fraction,unit):
    if not bool(torch.isfinite(fraction)):raise FloatingPointError("Nonfinite unconstrained coefficient")
    edited=current-fraction*torch.linalg.vector_norm(current)*unit
    edited=edited*(torch.linalg.vector_norm(current)/torch.linalg.vector_norm(edited).clamp_min(1e-8))
    return torch.where(fraction!=0,edited,current)

class ContinuousController(AuditedController):
    def __init__(self,*args,**kwargs):
        self.bundle=json.loads(Path(os.environ['ACCENT_STEERING_BUNDLE']).read_text())
        self.mode=os.environ['ACCENT_STEERING_MODE']
        super().__init__(*args,**kwargs)
        self.direction={'pilot':'raw ridge gradient'}
        self.edit_layer=15
        self.control_risk=torch.full((self.max_steps,),float('nan'),device=self.device)

    def reset_case(self,case,prompt_length):
        self.reset('always',prompt_length)
        cfg=self.bundle['cases'][case['pilot_source_id']]
        self.setting=cfg
        probe=self.bundle['fold_probes'][str(cfg['fold'])]
        self.beta=torch.tensor(probe['raw_beta'],device=self.device,dtype=torch.float64)
        self.bias=torch.tensor(probe['raw_intercept'],device=self.device,dtype=torch.float64)
        self.unit=torch.tensor(probe['unit_direction'],device=self.device,dtype=torch.float32)
        self.control_risk.fill_(float('nan'))
        self.held_risk=torch.zeros((),device=self.device,dtype=torch.float32)
        self.has_history=False

    def _layer_hook(self,index):
        parent=super()._layer_hook(index)
        if index!=15:return parent
        def hook(module,args,output):
            hidden=output[0] if isinstance(output,(tuple,list)) else output
            current=hidden[0,-1,:].float()
            self.hidden[self.step,index].copy_(current.detach())
            self.layer_calls[index]+=1
            begin=self.setting['control_start_code'];end=self.setting['control_end_code']
            active=(self.step>=begin and self.step<end)
            if active and (not self.has_history or (self.step-begin)%25==0):
                # Exactly four 25-code block means, quantized as the training
                # compact summaries; only the previous 100 generated states.
                history=self.hidden[self.step-100:self.step,15]
                pooled=history.reshape(4,25,896).mean(1).to(torch.float16).float().mean(0).double()
                self.held_risk=((pooled@self.beta)+self.bias).float()
                self.has_history=True
            if self.has_history:self.control_risk[self.step].copy_(self.held_risk.detach())
            if not active:
                fraction=torch.zeros((),device=self.device)
            elif self.mode=='affine':
                c=json.loads(os.environ['ACCENT_AFFINE_COEFFICIENTS'])
                fraction=c[0]+c[1]*self.held_risk
            else:raise ValueError(self.mode)
            self.alphas[self.step].copy_(fraction.detach())
            self.gate[self.step].copy_(fraction!=0)
            if not active:return None
            edited=signed_norm_edit(current,fraction,self.unit)
            value=hidden.clone();value[0,-1,:]=edited.to(hidden.dtype)
            if isinstance(output,tuple):return (value,)+output[1:]
            if isinstance(output,list):return [value]+output[1:]
            return value
        return hook

    def export(self,*args,**kwargs):
        arrays,details=super().export(*args,**kwargs)
        arrays['risk_before_edit']=self.control_risk[:self.step+1].cpu().numpy()
        details['continuous_controller']={'mode':self.mode,'probe_history_seconds':2,'update_seconds':.5,'affine_coefficients':json.loads(os.environ['ACCENT_AFFINE_COEFFICIENTS']),'coefficient_domain':'R2; signed, no clamp or hard bounds','norm_preserved':True,'probe_direction_not_proven_causal':True,'onset_policy':'Frozen baseline English scope plus2s; timing can shift under intervention; inspect independent LID afterwards','fold':self.setting['fold'],'control_start_code':self.setting['control_start_code'],'control_end_code':self.setting['control_end_code']}
        return arrays,details
