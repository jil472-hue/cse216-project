"""User-approved data expansion: exactly five original-recipe fits, no tuning."""
import os
import socket
from pathlib import Path
import json
import hashlib
import importlib.util
from collections import Counter, defaultdict
import math
import ast

assert os.environ.get('SLURM_JOB_ID', '').isdigit()
assert socket.gethostname().split('.')[0] == 'ssrde-c-a01'
assert all(os.environ.get(k) in (None,'','-1','NoDevFiles','none','None') for k in ('CUDA_VISIBLE_DEVICES','SLURM_JOB_GPUS','SLURM_STEP_GPUS'))
ROOT = Path('/var/tmp/accentcl_natural_expansion_v5_512_jil472/primary512_fit_stage2_mixed_runtime_v1_1')
CONTROL = Path('/var/tmp/accentcl_natural_expansion_v5_512_control_jil472/primary512_fit_stage2_mixed_runtime_v1')
OUT = Path('/var/tmp/accentcl_expand1152_v1_jil472/fit_original_recipe_v1')
FIT_CONTROL=Path('/var/tmp/accentcl_expand1152_v1_control_jil472/fit_original_recipe_v1')
PLAN=FIT_CONTROL/'PLAN.json'
assert Path(__file__).resolve()==FIT_CONTROL/'train_expanded.py'
SOURCE_PACKAGE=json.loads((FIT_CONTROL/'SOURCE_MANIFEST.json').read_bytes())
assert SOURCE_PACKAGE['new_fits']==5 and SOURCE_PACKAGE['fresh_confirmation_access'] is False
for source_name,source_hash in SOURCE_PACKAGE['source_hashes'].items():
    assert hashlib.sha256((FIT_CONTROL/source_name).read_bytes()).hexdigest()==source_hash

assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == '89a9b94afffd6508f75d97e3067e235373098a55189b523502bdd1dbc41a14b7'
assert os.environ.get('SLURM_CPUS_PER_TASK')=='4' and os.environ.get('SLURM_MEM_PER_NODE')=='16384'
assert not OUT.exists(), 'Do not overwrite diagnostic evidence'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()

assert sha(ROOT/'summary.json') == '43fdfeee1c5e9378784732cc0c0ba7017ecbcbe9c20b0f3e453b4740a64d8ea8'
spec = importlib.util.spec_from_file_location('fixed_source', CONTROL/'train_primary512.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
assert sha(CONTROL/'train_primary512.py') == '3cb3c6265f18453cedff07ff4b0ed005cc34aa7f2efdf09765fdeb8bf6822ded'
freeze = m.read(ROOT/'input_freeze.json'); pins = {}
for item in freeze['immutable_inputs'].values(): m.bind(item, pins)
cfg = m.read(CONTROL/'CONFIG.json')
old_cfg = m.read(m.bind(cfg['saved_replay_config'], pins))
rows = m.read(m.bind(old_cfg['eligible_rows'], pins))
expected = m.read(m.bind(old_cfg['input_freeze'], pins))['array_provenance']
import numpy as np
import joblib
from scipy.stats import spearmanr
assert np.__version__ == '1.26.4'
helper = m.definitions(cfg['saved_replay_helper'], ('canonical_inputs',),
    {'require': m.require, 'bind': m.bind, 'read': m.read, 'numeric_digest': m.numeric_digest}, pins)
old_x, old_y = helper['canonical_inputs'](np, old_cfg, rows, expected, pins)
new_rows, new_x, new_y, coverage = m.new_inputs(np, cfg, m.read(m.bind(cfg['generation_release'],pins)), m.read(m.bind(cfg['fold_freeze'],pins)), pins)
core = m.definitions(cfg['original_core'], m.CORE_NAMES,
    {'np': np, 'math': math, 'Counter': Counter, 'defaultdict': defaultdict}, pins)
all_rows = rows+new_rows
x = np.concatenate((old_x,new_x)); y = np.concatenate((old_y,new_y))
assert m.numeric_digest(np,new_x) == freeze['new_mean15_FP64_sha256']
assert m.numeric_digest(np,new_y) == freeze['new_y_FP64_sha256']
N = len(y)


BASE_N=N
FRESH=m.read(FIT_CONTROL/'ACTUAL_NEW_INPUTS.json')
assert FRESH['status']=='ALL_THREE_ACTUAL_COMPLETE_BOUND'
assert FRESH['generation_release']['sha256']=='557f494b80329175d30c7fa1b39cede04ae2a7a36e3f8d2a6359290069d75be7'
fresh_generation=m.read(m.bind(FRESH['generation_release'],pins))
fresh_folds=m.read(m.bind(FRESH['fold_freeze'],pins))
assert FRESH['fold_freeze']['sha256']=='ce3562cbc79638a75f3f7fafd15c61f5a9b7235bb388181f11b70ffb8234ff0d'
assert fresh_folds['before_generation_and_labels'] is True and fresh_folds['old_folds_unchanged'] is True
assert [v['index'] for v in FRESH['new_shards']]==[0,1,2]
for part in FRESH['new_shards']:
    for k,v in part.items():
        if isinstance(v,dict):m.bind(v,pins)
    done=m.read(Path(part['complete']['path']))
    assert done['schema']=='accentcl-expand1152-runtime-v1' and done['scored_coverage_passed'] is True
    expected_release=FRESH['producer_release_bindings'][part['index']]['release']
    assert FRESH['producer_release_bindings'][part['index']]['index']==part['index']
    expected_sha=('7f9a0205b6e8c3003b073e4f762c8d9e4f79246c0a804c0a4af7e65f7072305f' if part['index']==2 else FRESH['generation_release']['sha256'])
    assert expected_release['sha256']==expected_sha
    producer=m.read(m.bind(expected_release,pins))
    if part['index']==2:
        assert producer['parent_release']==FRESH['generation_release']
        assert producer['operational_recovery']['allowed_shards']==[2] and producer['operational_recovery']['scientific_changes'] is False
        assert producer['operational_recovery']['output_root']=='/tmp/accentcl_expand1152_shard2_tmp_v1_jil472'
        for key in ('all_cases','shards','contexts','fold_freeze','runtime_assets','qwen_inventory','scoring_frontend'):
            assert producer[key]==fresh_generation[key]
        assert str(Path(part['complete']['path']).parent)=='/tmp/accentcl_expand1152_shard2_tmp_v1_jil472/shard2/full'
    assert done['release_sha256']==expected_release['sha256'] and done['hostname'].split('.')[0]=='ssrde-c-a01'
    assert done['shard']==part['index'] and done['status']=='all_planned_attempts_retained_and_scoring_finished'
    for key,rel in [('attempts','attempts.jsonl'),('generation_check','generation_check.json'),('dataset_json','dataset/dataset.json'),('dataset_npz','dataset/dataset.npz')]:assert part[key]==done['completed_artifacts'][rel]
function_path=FIT_CONTROL/'new_inputs_288.py'
assert sha(function_path)=='6d315264195a27d8fe018cd517c6e7dde574ab141e8aea54f916477cd6904a54'
namespace=dict(m.__dict__);exec(compile(function_path.read_bytes(),str(function_path),'exec'),namespace)
extra_rows,extra_x,extra_y,extra_coverage=namespace['new_inputs'](np,FRESH,fresh_generation,fresh_folds,pins)
assert 922<=len(extra_rows)<=1152 and len({r['content_group'] for r in extra_rows})>=231
assert {r['content_group'] for r in all_rows}.isdisjoint(r['content_group'] for r in extra_rows)
for key in ('output_audio_sha256','target_audio_sha256'):
    assert {r[key] for r in all_rows}.isdisjoint(r[key] for r in extra_rows)
all_rows+=extra_rows;x=np.concatenate((x,extra_x));y=np.concatenate((y,extra_y));N=len(y)
assert len({r['key'] for r in all_rows})==N
assert sha(ROOT/'held_predictions.npz')=='45b5515924cd91e5f6d29ed15b83854c6b5c37b9f06947f1c6f1e3156873d53c'
fixed=m.controls(np,old_cfg,rows,old_y,pins)
OUT.mkdir();(OUT/'models').mkdir()
fit_records=[];candidate=np.full(N,np.nan);reference=np.full(N,np.nan);started=0
try:
    original_records=m.read(ROOT/'fit_records.json')
    for record in original_records:
        base_path=m.bind(record['model'],pins);saved=joblib.load(base_path)
        old_tr=saved['train_indices'];held=saved['held_old_indices'];fold=record['fold']
        tr=np.concatenate((old_tr,np.asarray([BASE_N+i for i,r in enumerate(extra_rows) if r['fold']!=fold],dtype=int)))
        held_new=np.asarray([i for i in range(2010,N) if all_rows[i]['fold']==fold],dtype=int)
        all_held=np.concatenate((held,held_new))
        assert not set(tr)&set(all_held)
        assert {all_rows[i]['content_group'] for i in tr}.isdisjoint(all_rows[i]['content_group'] for i in all_held)
        original_part=freeze['membership'][m.LEVELS[0][0]][str(fold)]
        assert np.array_equal(old_tr,np.asarray(original_part['train'])) and np.array_equal(held,np.asarray(original_part['held_old2010']))
        wr=core['weights']([all_rows[i] for i in tr]);alpha=8960*len(tr)/sum(bool(all_rows[i]['is_originalA']) for i in tr)
        started+=1
        model,=core['ridge_family'](x[tr],y[tr],wr,1,[alpha])
        assert model['alpha']==alpha and model['tail']['cap']==1
        candidate[all_held]=core['predict_raw'](model,x[all_held])
        reference[all_held]=core['predict_raw'](saved['model'],x[all_held])
        path=OUT/'models'/('expanded_fold'+str(fold)+'.joblib')
        joblib.dump({'schema':'accentcl-expanded-original-recipe-fold-v1','fold':fold,'train_indices':tr,'held_old_indices':held,'held_new_indices':held_new,'model':model},path,compress=3)
        fit_records.append({'fold':fold,'alpha':alpha,'previous_alpha':record['alpha'],'tail':model['tail'],'train_rows':len(tr),'held_old_rows':len(held),'held_new_rows':len(held_new),'model':m.descriptor(path)})
        print(json.dumps({'event':'expanded_model_saved','fold':fold,'fits_completed':len(fit_records)}),flush=True)
    assert started==len(fit_records)==5 and np.isfinite(candidate).all() and np.isfinite(reference).all()
    with np.load(ROOT/'held_predictions.npz',allow_pickle=False) as data:
        assert np.allclose(reference[:2010],data['incumbent_PLUS_new_all512'],rtol=0,atol=1e-12)
    report=core['report']
    primary=report(old_y,candidate[:2010],rows)
    summary={'schema':'accentcl-expanded-original-recipe-development-result-v1','job':os.environ['SLURM_JOB_ID'],'fits_completed':5,
      'plan':json.loads(PLAN.read_bytes()),'primary_expanded_old2010':primary,
      'previous_old2010':json.loads((ROOT/'summary.json').read_bytes())['reports']['incumbent_PLUS_new_all512']['natural'],
      'ten_gates':core['gates'](old_y,candidate[:2010],fixed,rows),
      'expanded_vs_previous_bootstrap':core['bootstrap'](old_y,candidate[:2010],reference[:2010],rows),
      'secondary_existing_new2019_expanded':report(new_y,candidate[2010:BASE_N],new_rows),
      'secondary_existing_new2019_previous':report(new_y,reference[2010:BASE_N],new_rows),
      'secondary_existing_new2019_bootstrap':core['bootstrap'](new_y,candidate[2010:BASE_N],reference[2010:BASE_N],new_rows),
      'extra_new_content_expanded':report(extra_y,candidate[BASE_N:],extra_rows),
      'extra_new_content_previous':report(extra_y,reference[BASE_N:],extra_rows),
      'extra_coverage':extra_coverage,
      'all_results_development_only':True,'fresh_confirmation_accessed':False,'steering_performed':False,'no_automatic_promotion':True}
    np.savez_compressed(OUT/'held_predictions.npz',expanded=candidate,previous=reference)
    def put(name,value):
        with (OUT/name).open('xb') as f:f.write((json.dumps(core['clean'](value),indent=2,allow_nan=False)+'\n').encode())
    put('summary.json',summary);put('fit_records.json',fit_records)
    put('input_freeze.json',{'plan_sha256':sha(PLAN),'previous_input_freeze_sha256':sha(ROOT/'input_freeze.json'),'immutable_inputs':pins,'existing_new2019_x_digest':m.numeric_digest(np,new_x),'existing_new2019_y_digest':m.numeric_digest(np,new_y),'extra288_x_digest':m.numeric_digest(np,extra_x),'extra288_y_digest':m.numeric_digest(np,extra_y),'actual_new_inputs':FRESH})
    put('COMPLETE.json',{'fits_completed':5,'status':'completed_user_approved_expanded-original-recipe','artifacts':[m.descriptor(OUT/n) for n in ('summary.json','fit_records.json','input_freeze.json','held_predictions.npz')],'models':[r['model'] for r in fit_records]})
except Exception as exc:
    import traceback
    (OUT/'ERROR.json').write_text(json.dumps({'fits_started':started,'error':repr(exc),'traceback':traceback.format_exc()},indent=2))
    raise
