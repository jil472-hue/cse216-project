"""Same original waveform language functions, new96 cohort, nativeGPU guard."""
import os,socket,json,hashlib,importlib.util
from pathlib import Path
from types import SimpleNamespace
assert os.environ.get('SLURM_JOB_ID') and socket.gethostname().split('.')[0]=='ssrde-c-n01'
P=Path(__file__).parent;R=Path('/var/tmp/accentcl_arm_postprocess_v2_jil472/runtime_root');source=R/'continuous_accent_probe_multinode_v1/acoustic_audit.py';assert hashlib.sha256(source.read_bytes()).hexdigest()=='49a39f321ff84e9ff30ea85b6de300346afa438a31ec288a9d098607255d881e'
prepared=json.loads((R/'qwen3_accent_pilot/accentcl_runtime/prepared.json').read_bytes());import torch,transformers
assert torch.cuda.is_available() and torch.__version__=='2.13.0+cu130' and transformers.__version__=='4.57.3'
spec=importlib.util.spec_from_file_location('frozen_waveform_lid_functions',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
args=SimpleNamespace(window_seconds=2.,hop_seconds=.25,english_probability=.80,max_chinese_probability=.10,language_margin=.40,rms_floor=.002,rms_relative=.08,inner_trim_seconds=.5,min_crop_seconds=3.,min_english_windows=3,localize_unknown=False,skip_whole_lid=False)
manifest=P/'NEW_ATTEMPTS.jsonl';inputs=module.load_rows([manifest],None);out=P/'language';out.mkdir();crop=out/'estimated_english_crops';crop.mkdir();(out/'rows').mkdir();lid=None;records=[]
(out/'config.json').write_text(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'thresholds':vars(args),'backend':'nativeGB10, originalsameartifactQA1602538passed'}))
for row in inputs:
 if lid is None and not row['generation_not_evaluable']:lid=module.WaveformLanguageID(prepared['whisper_model'],'cuda',4)
 try:record=module.audit_language(row,lid,args,crop)
 except Exception as e:record={**row,'status':'error','error':str(e)}
 records.append(record);(out/'rows'/(row['id']+'.json')).write_text(json.dumps(record,ensure_ascii=False));(out/'acoustic_language.json').write_text(json.dumps({'model':None if lid is None else lid.metadata,'records':records},ensure_ascii=False));(out/'status.json').write_text(json.dumps({'status':'building','done':len(records),'planned':len(inputs)}));print(json.dumps({'done':len(records),'status':record['status']}),flush=True)
(out/'status.json').write_text(json.dumps({'status':'complete','done':len(records),'planned':len(inputs)}))
