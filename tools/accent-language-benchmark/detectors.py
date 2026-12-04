"""Three evaluator adapters. Models load sequentially in separate CLI invocations.

No use of AutoModel for custom AccentCL/Vox-Profile heads. Strict weight loading.
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from common import ROOT, digest, load

def verify_asset(entry):
    p=Path(entry['path'])
    if 'sha256' in entry and digest(p)!=entry['sha256']: raise ValueError('Checkpoint hash changed')
    for rel,expected in entry.get('files',{}).items():
        if digest(p/rel)!=expected: raise ValueError(f'Asset hash changed: {rel}')
    return p

def code_root(lock, alias):
    spec=lock['code'][alias]; root=Path(spec['path'])
    head=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if head!=spec['commit']: raise ValueError('Code commit differs from asset lock')
    if subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip():
        raise ValueError('Upstream code working tree must be clean')
    return root

class Detector:
    def __init__(self, alias, asset_root, device):
        import torch
        self.torch=torch; self.alias=alias; self.device=device
        if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        lock=load(Path(asset_root)/'LOCK.json'); reg=load(ROOT/'registry.json')
        self.provenance={'alias':alias,'asset_lock_sha256':digest(Path(asset_root)/'LOCK.json'),
                         'torch':torch.__version__, 'device':device,'adapter_sha256':digest(__file__)}
        if alias=='accentcl':
            root=code_root(lock,'accentcl'); sys.path.insert(0,str(root))
            from src.accentcl.models.accentcl import WhisperCLAccentModel
            checkpoint=verify_asset(lock['hf']['accentcl']); whisper=verify_asset(lock['hf']['whisper'])
            if digest(checkpoint)!=reg['hf']['accentcl']['checkpoint_sha256']: raise ValueError('Unexpected study checkpoint')
            ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
            labels=ckpt['label2id']; self.labels=[n for n,i in sorted(labels.items(),key=lambda t:t[1])]
            if sorted(labels.values())!=list(range(7)) or 'chinese' not in labels: raise ValueError('Need seven-class Chinese checkpoint')
            self.model=WhisperCLAccentModel(num_classes=len(labels),label2id=labels,model_name=str(whisper))
            self.model.load_state_dict(ckpt['model'],strict=True); del ckpt
            self.target='chinese'
        elif alias=='mms':
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            p=verify_asset(lock['hf']['mms']); frontend=verify_asset(lock['hf']['mms_frontend'])
            if (p/'preprocessor_config.json').exists(): frontend=p
            self.extractor=AutoFeatureExtractor.from_pretrained(frontend,trust_remote_code=False)
            self.model=AutoModelForAudioClassification.from_pretrained(p,trust_remote_code=False,use_safetensors=True)
            self.labels=[self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
            self.target='Chinese'
        elif alias=='vox':
            root=code_root(lock,'vox'); base=verify_asset(lock['hf']['wavlm']); p=verify_asset(lock['hf']['vox'])
            parent=root/'src/model/accent/wavlm_accent.py'; text=parent.read_text(encoding='utf-8')
            changes={
                'from speechbrain.lobes.models.huggingface_transformers.huggingface import make_padding_masks':
                'def make_padding_masks(x, wav_len):\n    assert x.shape[0] == 1 and bool((wav_len == 1).all())\n    return torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)',
                'from revgrad import RevGrad': '',
                'self.processor(x[idx],': 'self.processor(x[idx].detach().cpu().numpy(),'}
            for old,new in changes.items():
                if text.count(old)!=1: raise ValueError(f'Upstream compatibility edit no longer matches: {old}')
                text=text.replace(old,new)
            text=text.replace("'microsoft/wavlm-large'",repr(str(base))).replace('"microsoft/wavlm-large"',repr(str(base)))
            config=load(p/'config.json')
            if config.get('pretrain_model','wavlm_large')!='wavlm_large' or config.get('apply_gradient_reversal',False):
                raise ValueError('Unsupported Vox checkpoint configuration')
            # Execute modified official code in memory; no upstream source is redistributed.
            import types
            module=types.ModuleType('benchmark_vox'); module.__file__=str(parent)
            sys.modules['benchmark_vox']=module; namespace=module.__dict__
            exec(compile(text,str(parent),'exec'),namespace)
            self.model=namespace['WavLMWrapper'](**config)
            from safetensors.torch import load_file
            self.model.load_state_dict(load_file(str(p/'model.safetensors')),strict=True)
            self.labels=reg['vox_labels']; self.target='East Asia'
            import hashlib
            self.provenance.update(parent_source_sha256=digest(parent),compatibility_source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                compatibility_changes=['single full unpadded batch1 mask','CPU numpy feature-extractor input','local pinned backbone','unused training-only RevGrad import removed'])
        else: raise ValueError(alias)
        if self.target not in self.labels: raise ValueError('Expected target label missing')
        self.model=self.model.float().to(device).eval()
        self.provenance.update(labels=self.labels,target=self.target)

    def score(self, wave):
        t=self.torch
        if wave.shape!=(96000,): raise ValueError('Require identical six-second 16kHz mono window')
        with t.inference_mode():
            x=t.from_numpy(wave).unsqueeze(0).to(self.device)
            if self.alias=='accentcl':
                _,logits,_=self.model.predict(x,length=t.tensor([len(wave)],device=self.device,dtype=t.long),return_feature=False)
            elif self.alias=='mms':
                inputs=self.extractor(wave,sampling_rate=16000,return_tensors='pt')
                logits=self.model(**{k:v.to(self.device) for k,v in inputs.items()}).logits
            else: logits=self.model(x)
            if tuple(logits.shape)!=(1,len(self.labels)) or not t.isfinite(logits).all(): raise ValueError('Invalid logits')
            values=t.softmax(logits.float(),dim=-1)[0].cpu().tolist()
        return dict(zip(self.labels,values))
