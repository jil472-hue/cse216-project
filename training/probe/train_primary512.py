"""One separately root-released remaining primary512 five-fit stage.

No work or scientific import on import. PENDING new-shard descriptors cannot run.
Only existing TRAIN matrices/metadata/OOF are read; no audio/raw traces/new scoring.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import traceback

CONTROL = Path('/var/tmp/accentcl_natural_expansion_v5_512_control_jil472/primary512_fit_stage2_mixed_runtime_v1')
OUTPUT = Path('/var/tmp/accentcl_natural_expansion_v5_512_jil472/primary512_fit_stage2_mixed_runtime_v1_1')
RUNTIME = Path('/var/tmp/accentcl_cpu_runtime_20261029_jil472/venv/bin/python')
NAMES = ('train_primary512.py', 'PLAN.json', 'CONFIG.json', 'INTERFACE_HANDOFF.json')
LEVELS = (('incumbent_PLUS_new_all512', 512),)
REUSED_SECONDARY = 'incumbent_PLUS_new_first256'
CONTROLS = ('past_all24mean_ridge_original_alpha', 'past_mean896_ridge_original_alpha',
            'train_mean', 'train_median', 'condition_mean', 'condition_median', 'metadata_alpha1', 'metadata_alpha1000')
CONDITIONS = ('read_en', 'read_cs', 'respond_zh_en', 'respond_zh_cs')
TARGET = 'continuous_unconditioned_7class_AccentCL_probability_chinese'
GENERATION_SHA = '845b716507eae0407c8435cd4a1cc869803b1d28baaf3c69b09ff61d69258934'
FOLD_SEED = '20261027:natural-v5-512-fold-v1/'
BUDGET = {'candidate_fits': 5, 'levels': 1, 'outer_folds': 5, 'held_rows_per_level': 2010,
          'new_control_fits': 0, 'inner_search_calibration_fits': 0, 'full_panel_final_fits': 0,
          'generation_scoring_protected_access_steering': 0}
RESOURCES = {'host': 'ssrde-c-a01', 'cpus': 4, 'memory_mib': 16384, 'gpus': 0, 'walltime_seconds': 3600}
CORE_NAMES = ('clean', 'weights', 'corr', 'metrics', 'report', 'tail_weight', 'standardize',
              'ridge_family', 'predict_raw', 'bootstrap', 'gates')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def descriptor(path):
    path = Path(path)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def bind(item, pins):
    require(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'}
            and type(item['bytes']) is int and item['bytes'] > 0
            and isinstance(item['sha256'], str) and re.fullmatch('[0-9a-f]{64}', item['sha256']), 'Actual path/bytes/SHA required; PENDING cannot run')
    path = Path(item['path'])
    require(path.is_absolute() and path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), 'Explicit regular immutable input only')
    before = path.stat()
    actual = descriptor(path)
    after = path.stat()
    require(actual == item and (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Input bytes changed: ' + str(path))
    require(pins.setdefault(str(path), item) == item, 'Conflicting descriptor')
    return path


def read(path):
    path = Path(path)
    require(path.suffix == '.json' and 0 < path.stat().st_size <= 64 * 2**20, 'Bounded explicit JSON only')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_rows(path):
    path = Path(path)
    require(path.suffix == '.jsonl' and path.stat().st_size <= 64 * 2**20, 'Bounded explicit JSONL only')
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def write(name, value, core=None):
    value = core['clean'](value) if core else value
    with (OUTPUT / name).open('xb') as stream:
        stream.write((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def numeric_digest(np, value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes(order='C')).hexdigest()


def definitions(item, names, namespace, pins):
    path = bind(item, pins)
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    require(len(nodes) == len(names) and {n.name for n in nodes} == set(names), 'Exact existing named function definitions required')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def native_producer(config, pins):
    gen = read(bind(config['native_generation_release'], pins))
    post = read(bind(config['native_postprocess_release'], pins))
    qa = read(bind(config['native_QA_pass'], pins))
    qr = read(bind(config['native_QA_release'], pins))
    require(config['native_generation_release']['sha256'] == '56d8b7b2bb2d7c80a05e2d875af783fb6c51d706f9f2381cfd7adaacde98f6f1'
            and gen['schema'] == 'accentcl-native-arm-generation-root-release-v2-gateway'
            and gen['generation_authorized'] is True and gen['scoring_authorized'] is False
            and gen['allowed_shards'] == [3] and gen['finite_budget'] == {'contents':128,'cases':512,'new_fits':0}, 'Distinct native generation authority required')
    require(config['native_postprocess_release']['sha256'] == 'a7ca0b153d92b8efd0659c25f7e513e373d4eca0af1298858a9f8c6867b01ab9'
            and post['schema'] == 'accentcl-native-shard3-postprocess-root-release-v1'
            and post['released_by'] == 'root' and post['postprocessing_authorized'] is True
            and post['generation_authorized'] is False and post['fits_authorized'] is False
            and post['root_review_accepts_full_PASS'] is True and post['allowed_shards'] == [3]
            and post['native_generation_release'] == config['native_generation_release']
            and post['qa_full_pass'] == config['native_QA_pass'] and post['qa_root_release'] == config['native_QA_release'], 'Separate genuine native scoring authority required')
    for item in post['sources'].values():
        bind(item, pins)
    require(post['sources']['build_dataset_native.py']['sha256'] == '7503c528bd4881d3c3dc691df5838090f532039123b4e8d78d3b8f1be6700463'
            and post['derived_prepared_source']['sha256'] == '56cbe6d5fc0a7e6fa624c2d68421f4895461f915a5c58307b6fd9224a10632e9', 'Only the reviewed operational builder/path remap is admitted')
    require(config['native_QA_release']['sha256'] == '375d3fa7c387e1dfa054249bdd39bfeb99b84b09cf1f3b06e0ff1dc51b50087c'
            and qa['schema'] == 'accentcl-native-fixed8-backend-qa-pass-v1'
            and qa['status'] == 'PASS_same_artifact_backend_qa'
            and qa['root_QA_release_sha256'] == config['native_QA_release']['sha256']
            and qr['qa_authorized'] is True and qr['released_by'] == 'root'
            and qa['job_id'] == post['qa_job_id'] == '1602538'
            and qa['ordered_case_ids'] == qr['expected_case_ids'] and len(qa['ordered_case_ids']) == 8,
            'Actual frozen-eight native backend PASS required')
    require(qa['all8retained'] is True and qa['eligible_reference_count'] == qa['valid_score_comparison_count'] == 8
            and all(qa['reference_eligible_by_condition'][c] == 2 for c in CONDITIONS)
            and qa['checkpoint_sha256'] == 'f4db857f696323d8a6c71073fff734c81dee33267a393b50c795f12ca9f86c93'
            and qa['thresholds'] == {'max_absolute_error_over_all7':.001,'mean_absolute_p_chinese_error':.0002}
            and qa['metrics']['max_absolute_probability_error_all7'] <= .001
            and qa['metrics']['mean_absolute_p_chinese_error'] <= .0002
            and qa['metrics']['LID_semantic_window_crop_exclusion_structure_exact'] is True
            and qa['metrics']['LID_crop_audio_hashes_exact'] is True, 'Original teacher/backend tolerance and language boundary checks required')
    require(set(qa['fullhashrecords']) == {'input_binding.json','score_comparisons.json','lid_comparisons.json','summary.json','SUBMISSION_BINDING.json','SUBMISSION_RECEIPT.json'}, 'Full native backend QA evidence closure required')
    for item in qa['fullhashrecords'].values():
        bind(item, pins)
    require(qa['runtime']['packages']['torch'] == '2.13.0+cu130' and qa['runtime']['packages']['transformers'] == '4.57.3'
            and gen['runtime_profile']['torch'] == '2.13.0+cu130'
            and gen['runtime_profile']['transformers'] == '4.52.3', 'Native generation/scoring runtime identities must stay honest')
    return {'native_generation':config['native_generation_release'],'native_postprocess':config['native_postprocess_release'],
            'actual_QA_PASS':config['native_QA_pass'],'QA_tolerances_unchanged':True,'native_runtime_not_labelled_x86':True}


def check_native_completion(config, done, index, expected, base, pins):
    require(index == 3 and done['schema'] == 'accentcl-native-shard3-postprocess-runtime-v1'
            and done['postprocess_release_sha256'] == expected['sha256']
            and done['native_generation_release_sha256'] == config['native_generation_release']['sha256']
            and done['shard'] == 3 and done['hostname'].split('.')[0] == 'ssrde-c-n01'
            and done['job_id'] == '1602544'
            and done['status'] == 'native_shard3_all_planned_attempts_retained_and_scoring_finished'
            and done['scored_coverage_passed'] is True and done['QA_full_PASS'] == config['native_QA_pass'],
            'Genuine completed native producer with original scored coverage required')
    qa = read(bind(config['native_QA_pass'], pins))
    require(done['native_runtime'] == qa['runtime'], 'Native scoring runtime differs from actual same-artifact PASS')
    bind(done['producer_binding'], pins)
    bind(done['operational_mirror'], pins)
    for field, relative in (('attempts','attempts.jsonl'),('generation_check','generation_check.json'),('dataset_json','dataset/dataset.json'),('dataset_npz','dataset/dataset.npz')):
        require(done['completed_artifacts'][relative] == config['new_shards'][3][field], 'Native closure fields differ from bound input')
    for relative in ('READOUT.json','acoustic_audit/config.json'):
        item = done['completed_artifacts'][relative]
        require(item['path'] == str(base / relative), 'Native evidence path escaped fixed shard')
        value = read(bind(item, pins))
        key = 'postprocess_release_sha256' if relative == 'READOUT.json' else 'release_sha256'
        require(value[key] == expected['sha256'], 'Native LID/readout source authority differs')



def compatible_producers(config, parent, pins):
    """Prove only the approved node/control metadata changed; no science import."""
    native_audit = native_producer(config, pins)
    parent_control = '/var/tmp/accentcl_natural_expansion_v5_512_control_jil472/generation'
    child_control = parent_control + '_b01_recovery1'
    child_pin, proof_pin = config['child_generation_release'], config['operational_compatibility_proof']
    require(child_pin['path'] == child_control + '/RELEASE.json'
            and proof_pin['path'] == child_control + '/COMPATIBILITY_PROOF.json', 'Exact child producer/proof paths')
    child, proof = read(bind(child_pin, pins)), read(bind(proof_pin, pins))
    require(proof['schema'] == 'accentcl-v5-512-node-operational-compatibility-v1'
            and proof['parent_control'] == parent_control and proof['child_control'] == child_control
            and proof['parent_release_sha256'] == GENERATION_SHA
            and proof['parent_release']['sha256'] == GENERATION_SHA
            and read(bind(proof['parent_release'], pins)) == parent,
            'Hash-bound exact parent producer and operational compatibility proof')
    require({k: v for k, v in parent.items() if k != 'reviewed_sources'}
            == {k: v for k, v in child.items() if k != 'reviewed_sources'},
            'Child release may differ only in reviewed_sources; cases/context/folds/models/runtime/scoring must remain identical')
    require(proof['parent_source_pins']['sha256'] == parent['reviewed_sources']['sha256']
            and proof['parent_source_pins']['bytes'] == parent['reviewed_sources']['bytes']
            and child['reviewed_sources'] == proof['child_source_pins']
            and child['reviewed_sources']['path'] == child_control + '/SOURCE_PINS.json',
            'Parent/child source manifests must join their corresponding release')
    parent_sources = read(bind(parent['reviewed_sources'], pins))
    require(read(bind(proof['parent_source_pins'], pins)) == parent_sources, 'Exact parent source manifest copy')
    child_sources = read(bind(child['reviewed_sources'], pins))
    require(set(parent_sources) == set(child_sources) == set(proof['source_transformations']), 'Exact same producer file set')
    approved = {
        'runtime_guard.py': ((parent_control, child_control), ('ssrde-c-a01', 'ssrde-c-b01'), ('SSRDE a01', 'SSRDE b01')),
        'pipeline.sh': ((parent_control, child_control),),
        'collect_metadata.py': (('ssrde-c-a01', 'ssrde-c-b01'), ('SSRDE a01', 'SSRDE b01')),
    }
    require(set(proof['changed_file_whitelist']) == set(approved), 'Only the exact three frozen operational source edits are admitted; run_lid remains unchanged')
    verified_sources = {}
    for name, parent_sha in parent_sources.items():
        require(Path(name).name == name, 'Producer basename required')
        record = proof['source_transformations'][name]
        parent_item = {'path': parent_control + '/' + name, 'bytes': record['bytes_parent'], 'sha256': parent_sha}
        child_item = {'path': child_control + '/' + name, 'bytes': record['bytes_child'], 'sha256': child_sources[name]}
        require(0 < record['bytes_parent'] <= 1048576 and 0 < record['bytes_child'] <= 1048576,
                'Bounded producer text source only')
        parent_bytes, child_bytes = bind(parent_item, pins).read_bytes(), bind(child_item, pins).read_bytes()
        require(record['parent_sha256'] == parent_sha and record['child_sha256'] == child_sources[name], 'Producer source manifest/proof join')
        expected, expected_replacements = parent_bytes, []
        for old, new in approved.get(name, ()):
            count = expected.count(old.encode())
            require(count > 0, 'Approved operational substitution disappeared')
            expected_replacements.append({'parent': old, 'child': new, 'occurrences': count})
            expected = expected.replace(old.encode(), new.encode())
        require(record['replacements'] == expected_replacements and expected == child_bytes,
                'Producer source contains changes beyond exact approved CONTROL/hostname/error-label replacements')
        inverse = child_bytes
        for replacement in reversed(expected_replacements):
            old, new = replacement['parent'].encode(), replacement['child'].encode()
            require(inverse.count(new) == replacement['occurrences'], 'Inverse replacement count differs')
            inverse = inverse.replace(new, old)
        inverse_sha = hashlib.sha256(inverse).hexdigest()
        require(inverse == parent_bytes and inverse_sha == parent_sha
                and record['inverse_transform_sha256'] == parent_sha and record['inverse_exact_parent_bytes'] is True,
                'Inverse operational substitutions must recover exact original SOURCE_PINS bytes/SHA')
        if name not in approved:
            require(child_sources[name] == parent_sha and child_bytes == parent_bytes, 'All other producer files are byte-identical')
        verified_sources[name] = {'parent_sha256': parent_sha, 'child_sha256': child_sources[name], 'inverse_sha256': inverse_sha}
    for field, value in proof['unchanged_release_fields'].items():
        require(parent[field] == child[field] == value, 'Claimed invariant release field differs: ' + field)
    bindings = config['producer_release_bindings']
    require([b['index'] for b in bindings] == [0, 1, 2, 3]
            and all(set(b) == {'index', 'release'} for b in bindings), 'Four explicit per-shard producer releases')
    expected = {0: config['generation_release'], 1: config['generation_release'], 2: child_pin, 3: config['native_postprocess_release']}
    require(all(b['release'] == expected[b['index']] for b in bindings), 'Only original producer0/1 and compatible child producer2/3 are allowed')
    return expected, {'parent_release': config['generation_release'], 'child_release': child_pin,
        'compatibility_proof': proof_pin, 'producer_release_bindings': bindings,
        'producer_sources_forward_and_inverse_verified': verified_sources,
        'release_fields_identical_except_reviewed_sources': True,
        'scientific_generation_scoring_features_data_and_folds_unchanged': True,
        'x86_generation_shard2_relocated_a01_to_b01': True, 'native_shard3_producer': native_audit}


def guard(args):
    require(os.name == 'posix' and os.environ.get('SLURM_JOB_ID', '').isdigit()
            and socket.gethostname().split('.')[0] == 'ssrde-c-a01'
            and os.environ.get('SLURM_CPUS_PER_TASK') == '4' and os.environ.get('SLURM_MEM_PER_NODE') == '16384', 'Exact a01 CPU4/16GiB allocation required')
    require(all(os.environ.get(k) in (None, '', '-1', 'NoDevFiles', 'none', 'None') for k in ('CUDA_VISIBLE_DEVICES', 'SLURM_JOB_GPUS', 'SLURM_STEP_GPUS')), 'CPU-only fit')
    require(not any(k in sys.modules for k in ('numpy', 'scipy', 'sklearn', 'joblib', 'torch', 'soundfile', 'transformers')), 'New root fit authority precedes numerical imports')
    require(Path(__file__).resolve() == CONTROL / NAMES[0] and Path(sys.executable) == RUNTIME and sys.version_info[:3] == (3, 11, 15), 'Exact source/interpreter required')
    task = '/var/tmp/accentcl_primary512_fit_stage2_mixed_runtime_v1_' + os.environ['SLURM_JOB_ID']
    require(sys.pycache_prefix == os.environ.get('PYTHONPYCACHEPREFIX') == task + '/pycache'
            and os.environ.get('TMPDIR') == task + '/tmp'
            and all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')), 'Fresh var/tmp job cache/tmp and original four-thread arithmetic required')
    require(args.config == CONTROL / 'CONFIG.json' and args.release == CONTROL / 'ROOT_FIT_RELEASE.json', 'Exact new config/release paths')
    pins = {}
    cfg_pin = {'path': str(args.config), 'bytes': args.config.stat().st_size, 'sha256': args.config_sha256}
    rel_pin = {'path': str(args.release), 'bytes': args.release.stat().st_size, 'sha256': args.release_sha256}
    config, release = read(bind(cfg_pin, pins)), read(bind(rel_pin, pins))
    require(config['schema'] == 'natural-v5-primary512-stage2-mixed-runtime-config-v1' and config['source_preparation_only'] is True, 'Fixed source-only configuration')
    require(release['schema'] == 'natural-v5-primary512-stage2-mixed-runtime-root-release-v1' and release['released_by'] == 'root'
            and release['fit_authorized'] is True and release['config'] == cfg_pin and release['budget'] == BUDGET
            and release['resources'] == RESOURCES and release['output_directory'] == str(OUTPUT)
            and release['no_generation_scoring_protected_access_or_steering'] is True
            and release['no_retry_resume_search_or_automatic_promotion'] is True
            and set(release['sources']) == set(NAMES), 'Separate finite remaining primary512 five-fit root release required')
    for name in NAMES:
        bind({'path': str(CONTROL / name), 'bytes': (CONTROL / name).stat().st_size, 'sha256': release['sources'][name]}, pins)
    require(config['source'] == pins[str(CONTROL / NAMES[0])] and config['plan'] == pins[str(CONTROL / 'PLAN.json')], 'CONFIG source/plan must equal reviewed source manifest')
    plan = read(bind(config['plan'], pins))
    require(plan['fit_budget'] == BUDGET and plan['resources'] == RESOURCES and plan['stage_level'] == LEVELS[0][0]
            and plan['stage_role'] == 'sole_primary_all512' and plan['reused_secondary_level'] == REUSED_SECONDARY
            and plan['training_levels'] == [dict(name=n, new_planned_contents=k) for n, k in LEVELS], 'Frozen sole primary512/five NEW fits with immutable reused first256 results')
    require(config['new_dataset_inputs_status'] == 'ACTUAL_BOUND_ALL_FOUR_COMPLETE'
            and release['new_shards'] == config['new_shards'] and [s['index'] for s in config['new_shards']] == [0, 1, 2, 3]
            and release['producer_release_bindings'] == config['producer_release_bindings']
            and release['operational_compatibility_proof'] == config['operational_compatibility_proof'], 'All four full shard inputs must be actually bound; PENDING cannot run')
    old_config = read(bind(config['saved_replay_config'], pins))
    require(config['saved_replay_helper']['sha256'] == '619bf38b9e2e6f24fff80819f9dbb7fc3cbd8bb50e88a0a7b67ee76cb689374a'
            and config['saved_replay_config']['sha256'] == '90a250440189d186b9d6c887b8e02e888ae4da8a915ab53e49c5b4113d4e1dd7'
            and old_config['original_core']['sha256'] == '8af7c4cd3f278deb5d9b13e27a16f9223b722102287bf14c0865b64fd14b653e', 'Exact audited canonical constructor/core')
    require(config['original_core']['sha256'] == old_config['original_core']['sha256'], 'Unchanged core bytes at durable path')
    bind(config['original_core'], pins)
    bind(config['saved_replay_helper'], pins)
    origin_complete = read(bind(old_config['origin_complete'], pins))
    require(origin_complete['status'] == 'completed_fixed_TRAIN_learning_curve'
            and all(origin_complete['artifacts'][artifact] == old_config[field] for artifact, field in
                    (('eligible_rows.json', 'eligible_rows'), ('input_freeze.json', 'input_freeze'), ('membership.json', 'fold_membership'), ('OOF_predictions.jsonl', 'existing_oof'))), 'Unchanged old2010 artifact chain')
    verified = read(bind(config['actual_selection_verification'], pins))
    folds = read(bind(config['fold_freeze'], pins))
    generation = read(bind(config['generation_release'], pins))
    require(config['generation_release']['sha256'] == GENERATION_SHA and generation['released_by'] == 'root'
            and generation['planned_contents'] == 512 and generation['planned_cases'] == 2048
            and generation['actual_selection_verification'] == config['actual_selection_verification']
            and generation['fold_freeze'] == config['fold_freeze'], 'Actual new generation/verification/fold chain')
    require(verified['status'] == 'PASS_existing_selection_and_label_blind_fold_freeze' and verified['folds'] == config['fold_freeze']
            and folds['schema'] == 'natural-v5-512-label-blind-content-fold-freeze-v1'
            and folds['policy'] == {'seed_prefix': FOLD_SEED, 'rule': 'int(sha256(seed_prefix+content_group).hexdigest(),16)%5', 'before_new_generation_or_scoring': True, 'original2010_fold_map_changed': False}
            and folds['full_cases'] == verified['products']['full_cases.jsonl'] == generation['all_cases'], 'Pre-label frozen new group folds')
    expected_groups = [f'natural_v5_512_train_{i:03d}' for i in range(512)]
    require(list(folds['content_group_to_fold']) == expected_groups and all(folds['content_group_to_fold'][g] == int(hashlib.sha256((FOLD_SEED + g).encode()).hexdigest(), 16) % 5 for g in expected_groups), 'Exact512 frozen group-fold assignments')
    producer_releases, producer_audit = compatible_producers(config, generation, pins)
    for shard in config['new_shards']:
        require(set(shard) == {'index', 'complete', 'attempts', 'generation_check', 'dataset_json', 'dataset_npz'}, 'Exact minimal new shard interface')
        base = (Path('/var/tmp/accentcl_arm_postprocess_v2_jil472/shard3/full') if shard['index'] == 3 else Path('/var/tmp/accentcl_natural_expansion_v5_512_jil472') / f"shard{shard['index']}" / 'full')
        for field, relative in (('complete', 'COMPLETE.json'), ('attempts', 'attempts.jsonl'), ('generation_check', 'generation_check.json'), ('dataset_json', 'dataset/dataset.json'), ('dataset_npz', 'dataset/dataset.npz')):
            require(shard[field]['path'] == str(base / relative), 'Future dataset path escaped its fixed new shard')
            bind(shard[field], pins)
        done = read(Path(shard['complete']['path']))
        if shard['index'] == 3:
            check_native_completion(config, done, 3, producer_releases[3], base, pins)
        else:
            require(done['schema'] == 'accentcl-natural-expansion-v5-512-runtime-v1' and done['release_sha256'] == producer_releases[shard['index']]['sha256'] and done['shard'] == shard['index']
                    and done['hostname'].split('.')[0] == ('ssrde-c-a01' if shard['index'] < 2 else 'ssrde-c-b01')
                    and done['status'] == 'all_planned_attempts_retained_and_scoring_finished' and done['scored_coverage_passed'] is True
                    and all(done['completed_artifacts'][relative] == shard[field] for field, relative in
                            (('attempts', 'attempts.jsonl'), ('generation_check', 'generation_check.json'), ('dataset_json', 'dataset/dataset.json'), ('dataset_npz', 'dataset/dataset.npz'))), 'All four completed generation/scoring shards must pass unchanged coverage')
            for relative in ('READOUT.json', 'acoustic_audit/config.json'):
                item = done['completed_artifacts'][relative]
                require(item['path'] == str(base / relative), 'Producer evidence path escaped its completed shard')
                producer_record = read(bind(item, pins))
                require(producer_record['release_sha256'] == producer_releases[shard['index']]['sha256'],
                        'Scoring/LID producer release differs from this shard producer')
    prior = config['reused_first256']
    require(set(prior) == {'complete', 'root_release', 'input_freeze', 'fit_records', 'held_predictions', 'summary', 'models'}, 'Exact immutable prior-stage interface')
    for key in ('complete', 'root_release', 'input_freeze', 'fit_records', 'held_predictions', 'summary'):
        bind(prior[key], pins)
    low_done, low_release = read(Path(prior['complete']['path'])), read(Path(prior['root_release']['path']))
    require(low_done['status'] == 'completed_exact_first256_fixed5fit_secondary_development'
            and low_done['fits_completed'] == 5 and low_done['root_fit_release_sha256'] == prior['root_release']['sha256']
            and low_release['budget'] == BUDGET and low_release['fit_authorized'] is True
            and low_release['schema'] == 'natural-v5-first256-stage1-root-release-v1'
            and low_release['resources'] == RESOURCES and low_release['new_shards'] == config['new_shards'][:2]
            and low_done['models'] == prior['models'] and len(prior['models']) == 5,
            'Completed prespecified first256 five-fit stage must be reused, never retrained')
    for key, filename in (('input_freeze', 'input_freeze.json'), ('fit_records', 'fit_records.json'),
                           ('held_predictions', 'held_predictions.npz'), ('summary', 'summary.json')):
        require(low_done['artifacts'][filename] == prior[key], 'Prior-stage artifact chain')
    for model in prior['models']:
        bind(model, pins)  # Opaque hash verification only; no joblib load or re-prediction.
    require(not OUTPUT.exists() and not any(p.is_symlink() for p in (OUTPUT, *OUTPUT.parents)), 'Fresh fit output only; no automatic resume')
    return config, old_config, generation, folds, pins, producer_audit


def controls(np, old_config, rows, y, pins):
    result = {name: np.full(2010, np.nan) for name in CONTROLS}
    seen = 0
    for record in read_rows(bind(old_config['existing_oof'], pins)):
        if record['level'] != 'original_PLUS_all256':
            continue
        i = record['row_index']
        require(i == seen and i < 2010 and all(record[k] == rows[i][k] for k in ('key', 'id', 'content_group', 'source_component', 'fold', 'condition', 'is_original')) and float(record['y']) == float(y[i]), 'Exact old held OOF target/ownership/order')
        for name in CONTROLS:
            result[name][i] = record['predictions'][name]
        seen += 1
    require(seen == 2010 and all(np.isfinite(v).all() for v in result.values()), 'Exact eight saved controls, no refits')
    return result


def new_inputs(np, config, generation, folds, pins):
    records, features, targets, coverage = [], [], [], []
    for shard in config['new_shards']:
        index = shard['index']
        cases = read_rows(bind(generation['shards'][index]['cases'], pins))
        by_id = {c['id']: c for c in cases}
        attempts = read_rows(Path(shard['attempts']['path']))
        attempt_by_id = {a['id']: a for a in attempts}
        check = read(Path(shard['generation_check']['path']))
        require(len(cases) == len(by_id) == len(attempts) == len(attempt_by_id) == 512 and set(by_id) == set(attempt_by_id)
                and len({c['content_group'] for c in cases}) == 128 and Counter(c['condition'] for c in cases) == dict.fromkeys(CONDITIONS, 128)
                and check['planned'] == check['attempted'] == 512 and check['coverage_gate_passed'] is True
                and check['manifest_id_and_count_exact_match'] is True and check['all_statuses_known_and_consistent'] is True
                and all(check['per_condition'][c]['planned'] == check['per_condition'][c]['attempted'] == 128 and check['per_condition'][c]['at_least_80pct'] is True for c in CONDITIONS), 'Preserved full512-attempt denominator')
        for ident, attempt in attempt_by_id.items():
            require(attempt['case'] == attempt['input'] == by_id[ident] and attempt['status'] == attempt['generation_status']
                    and attempt['status'] in ('ok', 'truncated', 'error') and attempt['run_config']['cases_sha256'] == generation['shards'][index]['cases']['sha256']
                    and attempt['run_config']['max_new_tokens'] == 3072 and attempt['run_config']['seed'] == 42
                    and attempt['run_config']['decoder_seed'] == 43, 'Exact frozen single-attempt source/config')
        metadata = read(bind(shard['dataset_json'], pins))
        cfg = metadata['config']
        done = read(bind(shard['complete'], pins))
        base = Path(shard['complete']['path']).parent
        auxiliary = {}
        for relative in ('READOUT.json', 'dataset/config.json', 'dataset/status.json', 'acoustic_audit/acoustic_language.json'):
            item = done['completed_artifacts'][relative]
            require(item['path'] == str(base / relative), 'Completed auxiliary metadata path escaped full shard')
            auxiliary[relative] = bind(item, pins)
        readout = read(auxiliary['READOUT.json'])
        require(read(auxiliary['dataset/config.json']) == cfg and read(auxiliary['dataset/status.json'])['dataset_npz_sha256'] == shard['dataset_npz']['sha256']
                and readout['planned'] == 512 and readout['coverage_passed'] is True
                and readout['dataset_npz'] == shard['dataset_npz'] and readout['dataset_metadata'] == shard['dataset_json']
                and readout['scoring_config'] == done['completed_artifacts']['dataset/config.json'], 'Actual completed readout/config/status agree')
        expected = {'target': TARGET, 'feature_seconds': 2.0, 'minimum_feature_seconds': 2.0, 'forecast_gap_seconds': .5,
                    'target_seconds': 6.0, 'mixed_extra_trim_seconds': 1.0, 'max_anchors': 1, 'exclude_mixed': False,
                    'class_gate': None, 'confidence_gate': None, 'human_severity_ground_truth': False}
        require(all(cfg.get(k) == v for k, v in expected.items()) and cfg['manifest'] == shard['attempts']['path'] and cfg['manifest_sha256'] == shard['attempts']['sha256']
                and cfg['language_audit'] == str(auxiliary['acoustic_audit/acoustic_language.json'])
                and cfg['language_audit_sha256'] == done['completed_artifacts']['acoustic_audit/acoustic_language.json']['sha256']
                and cfg['feature_version'] == 'talker-all24-compact25-v1'
                and cfg['checkpoint_sha256'] == 'f4db857f696323d8a6c71073fff734c81dee33267a393b50c795f12ca9f86c93'
                and cfg['builder_sha256'] == ('7503c528bd4881d3c3dc691df5838090f532039123b4e8d78d3b8f1be6700463' if index == 3 else '7f7c98ef287dd5ea4ad50dabc730f6bdb297f678610f916ad2a6ac22378b58b3')
                and cfg['scorer_source_sha256'] == '0d46c618a6b5f4ad1018cf6393f47908c7619556eb36a7452806aa4db8b9e00b'
                and cfg['prepared_metadata_sha256'] == ('56cbe6d5fc0a7e6fa624c2d68421f4895461f915a5c58307b6fd9224a10632e9' if index == 3 else '15b4908b0bd6ed7947b5ba29d9cafc6210015c84c1c82b93b2e777008f130450')
                and metadata['npz_path'] == shard['dataset_npz']['path'] and metadata['npz_sha256'] == shard['dataset_npz']['sha256'], 'Unchanged teacher/canonical compact-mean builder and immutable dataset')
        with np.load(bind(shard['dataset_npz'], pins), allow_pickle=False) as archive:
            require(set(archive.files) == {'X', 'y', 'layers', 'split', 'content_group', 'record_key'}, 'Exact TRAIN dataset archive fields')
            x, y = archive['X'].copy(), archive['y'].copy()
            layers, splits, groups, keys = (archive[k].copy() for k in ('layers', 'split', 'content_group', 'record_key'))
        rows = metadata['records']
        require(x.dtype == y.dtype == np.float32 and x.shape == (len(rows), 24, 896) and y.shape == (len(rows),)
                and np.array_equal(layers, np.arange(24)) and np.isfinite(x).all() and np.isfinite(y).all()
                and np.all((y >= 0) & (y <= 1)) and len({r['id'] for r in rows}) == len(rows), 'Finite canonical FP32 one-anchor-per-case dataset')
        for i, row in enumerate(rows):
            case, attempt = by_id[row['id']], attempt_by_id[row['id']]
            require(row['row_index'] == i and row['key'] == str(keys[i]) and row['content_group'] == str(groups[i]) == case['content_group']
                    and row['split'] == str(splits[i]) == 'train' and all(row.get(k) == case.get(k) for k in ('condition', 'task', 'source_text_ids', 'english_target_text', 'input_context_id'))
                    and float(row['y']) == float(row['probabilities']['chinese']) and np.float32(row['y']) == y[i] and len(row['probabilities']) == 7
                    and row['target_name'] == TARGET and attempt['status'] == 'ok'
                    and row['features_sha256'] == attempt['artifact_sha256']['features.npz']
                    and row['output_audio_sha256'] == attempt['output_audio_sha256'], 'New row/canonical target/source ownership')
            capture = attempt['raw_l15_capture_details']
            require(capture['same_original_forward_pass_as_saved_waveform'] is True and capture['pooled_window_means_byte_equal'] is True
                    and capture['no_replay_or_steering'] is True and capture['layer'] == 15, 'Original-forward canonical compact capture provenance')
            fs, fe, ts, te = (float(row[k]) for k in ('feature_start_s', 'feature_end_s', 'target_start_s', 'target_end_s'))
            require(abs(fe-fs-2) <= 1e-7 and abs(ts-fe-.5) <= 1e-7 and abs(te-ts-6) <= 1e-7
                    and abs(float(row['anchor_s'])-fe) <= 1e-7 and row['feature_state_count'] == 100
                    and len(row['feature_window_indices']) == 4 and np.all(np.diff(row['feature_window_indices']) == 1)
                    and row['feature_available_by_anchor'] is True and row['sample_rate'] == 24000
                    and row['target_start_sample'] == round(ts*24000) and row['target_end_sample_exclusive'] == round(te*24000)
                    and fs >= float(row['language_scope']['start_s'])-1e-7 and te <= float(row['language_scope']['end_s'])+1e-7, 'Original past100-state/0.5gap/future6s causal boundaries')
            group = row['content_group']
            ordinal = int(group.rsplit('_', 1)[1])
            require(group == f'natural_v5_512_train_{ordinal:03d}' and ordinal // 128 == index, 'Frozen content ordinal/shard')
            records.append({**row, 'fold': folds['content_group_to_fold'][group], 'source_component': group,
                            'recording_key': row['id'], 'is_original': False, 'is_originalA': False, 'new_content_index': ordinal})
            features.append(x[i, 15].astype(np.float64)); targets.append(float(y[i]))
        scored = Counter(r['condition'] for r in rows)
        require(5*len(rows) >= 4*512 and all(5*scored[c] >= 4*128 for c in CONDITIONS), 'Unchanged scored overall/per-condition80percent coverage')
        coverage.append({'shard': index, 'planned_contents': 128, 'planned_attempts': 512, 'admitted_rows': len(rows), 'admitted_contents': len({r['content_group'] for r in rows}), 'by_condition': dict(scored), 'exclusions': metadata['exclusions']})
    order = sorted(range(len(records)), key=lambda i: (records[i]['new_content_index'], CONDITIONS.index(records[i]['condition'])))
    return [records[i] for i in order], np.stack([features[i] for i in order]), np.asarray([targets[i] for i in order]), coverage


def reused_secondary(np, config, old_config, rows, old_x, old_y, new_rows, new_x, new_y, pins):
    """Load the immutable old2010 held stream; zero low-stage fit/predict calls."""
    prior = config['reused_first256']
    freeze = read(bind(prior['input_freeze'], pins))
    records = read(bind(prior['fit_records'], pins))
    prefix_indices = [i for i, r in enumerate(new_rows) if r['new_content_index'] < 256]
    require(prefix_indices == list(range(len(prefix_indices))), 'First256 must remain the same ordered prefix')
    prefix_rows = [new_rows[i] for i in prefix_indices]
    require(freeze['old_mean15_FP64_sha256'] == numeric_digest(np, old_x)
            and freeze['old_y_FP64_sha256'] == numeric_digest(np, old_y)
            and freeze['immutable_inputs'][old_config['eligible_rows']['path']] == old_config['eligible_rows']
            and freeze['new_ordered_keys'] == [r['key'] for r in prefix_rows]
            and freeze['new_mean15_FP64_sha256'] == numeric_digest(np, new_x[prefix_indices])
            and freeze['new_y_FP64_sha256'] == numeric_digest(np, new_y[prefix_indices]),
            'Prior prediction manifest must match exact old2010 identities and unchanged first256 TRAIN inputs')
    require(len(records) == 5 and set(freeze['membership']) == {REUSED_SECONDARY}, 'Exactly five prior fold records')
    for fold in range(5):
        held = [i for i, r in enumerate(rows) if r['fold'] == fold]
        train = [i for i, r in enumerate(rows) if r['fold'] != fold]
        train += [2010+i for i, r in enumerate(prefix_rows) if r['fold'] != fold]
        alpha = 8960*len(train)/sum(bool(rows[i]['is_originalA']) for i in train if i < 2010)
        expected = freeze['membership'][REUSED_SECONDARY][str(fold)]
        record = records[fold]
        require(expected == {'train': train, 'held_old2010': held, 'alpha': alpha}
                and record['level'] == REUSED_SECONDARY and record['fold'] == fold
                and record['TRAIN_rows'] == len(train) and record['alpha'] == alpha
                and record['TRAIN_indices_sha256'] == numeric_digest(np, np.asarray(train, dtype=np.int64))
                and record['model'] == prior['models'][fold], 'Exact prior old2010 held order, TRAIN membership, original alpha and model pins')
    with np.load(bind(prior['held_predictions'], pins), allow_pickle=False) as archive:
        require(set(archive.files) == {REUSED_SECONDARY}, 'One exact prior low-stage held prediction stream')
        prediction = archive[REUSED_SECONDARY].copy()
    require(prediction.dtype == np.float64 and prediction.shape == (2010,) and np.isfinite(prediction).all(), 'Finite exact old2010 raw reused held stream')
    return prediction, {'source_complete': prior['complete'], 'source_predictions': prior['held_predictions'],
        'source_input_freeze': prior['input_freeze'], 'source_fit_records': prior['fit_records'],
        'models_hash_bound_not_deserialized': prior['models'], 'prediction_FP64_sha256': numeric_digest(np, prediction),
        'old2010_row_manifest_and_folds_verified': True, 'first256_inputs_unchanged': True,
        'models_reused': 5, 'new_secondary_fits_or_predictions': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'release'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('config-sha256', 'release-sha256'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    config, old_config, generation, folds, pins, producer_audit = guard(args)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    fits = 0
    try:
        rows = read(bind(old_config['eligible_rows'], pins))
        freeze = read(bind(old_config['input_freeze'], pins))['array_provenance']
        old_membership = read(bind(old_config['fold_membership'], pins))['original_PLUS_all256']
        # Normalized eligible_rows deliberately omits split. Its persisted
        # cohort flags are verified here; canonical_inputs below verifies exact
        # TRAIN1000 ownership/global indices and generated raw split='train'.
        require(len(rows) == 2010 and len({r['key'] for r in rows}) == 2010 and len({r['content_group'] for r in rows}) == 524
                and all(r['is_original'] is (i < 1000) and r['is_originalA'] is (i < 500)
                        for i, r in enumerate(rows))
                and freeze['mean15_FP64_sha256'] == '48b8f46c2fa36666f6f45eb546886e89785e9b6a78b4dc518e5e5fdf9a5ba786'
                and freeze['y_FP64_sha256'] == '43e4b2f42a7cdcc8d8b4c0da5022cec3a7e8f7a912c33b4b1a1e1b09e2e82b32', 'Exact original2010/524/first500 reference fingerprints')
        import numpy as np
        import joblib
        import scipy
        require(np.__version__ == '1.26.4' and joblib.__version__ == '1.5.3'
                and scipy.__version__ == '1.16.3', 'Frozen numerical/model serialization/metric runtime')
        helper = definitions(config['saved_replay_helper'], ('canonical_inputs',), {'require': require, 'bind': bind, 'read': read, 'numeric_digest': numeric_digest}, pins)
        old_x, old_y = helper['canonical_inputs'](np, old_config, rows, freeze, pins)
        fixed = controls(np, old_config, rows, old_y, pins)
        core = definitions(config['original_core'], CORE_NAMES, {'np': np, 'math': math, 'Counter': Counter, 'defaultdict': defaultdict}, pins)
        new_rows, new_x, new_y, coverage = new_inputs(np, config, generation, folds, pins)
        low, reused = reused_secondary(np, config, old_config, rows, old_x, old_y, new_rows, new_x, new_y, pins)
        all_rows, x, y = rows + new_rows, np.concatenate((old_x, new_x)), np.concatenate((old_y, new_y))
        require(len({r['key'] for r in all_rows}) == len(all_rows) and {r['content_group'] for r in rows}.isdisjoint(r['content_group'] for r in new_rows), 'No old/new key or content overlap')
        for field in ('output_audio_sha256', 'target_audio_sha256'):
            old_values, owners = {r[field] for r in rows}, {}
            for row in new_rows:
                require(row[field] not in old_values and owners.setdefault(row[field], row['content_group']) == row['content_group'], 'New physical waveform/crop duplicates old or another new group; STOP, no fold reassignment')
        membership = {}
        for name, limit in LEVELS:
            membership[name] = {}
            for fold in range(5):
                old_train = [i for i, r in enumerate(rows) if r['fold'] != fold]
                held = [i for i, r in enumerate(rows) if r['fold'] == fold]
                train = old_train + [2010+i for i, r in enumerate(new_rows) if r['new_content_index'] < limit and r['fold'] != fold]
                require(old_membership[str(fold)]['admitted_train'] == old_train and old_membership[str(fold)]['common_held'] == held and train and held, 'Exact old outer membership')
                for field in ('source_component', 'content_group', 'recording_key', 'output_audio_sha256', 'target_audio_sha256'):
                    require({all_rows[i][field] for i in train}.isdisjoint(all_rows[i][field] for i in held), 'Outer group/physical leakage')
                membership[name][str(fold)] = {'train': train, 'held_old2010': held, 'alpha': 8960*len(train)/sum(bool(all_rows[i]['is_originalA']) for i in train)}
        write('input_freeze.json', {'immutable_inputs': pins, 'old_mean15_FP64_sha256': numeric_digest(np, old_x), 'old_y_FP64_sha256': numeric_digest(np, old_y),
              'new_mean15_FP64_sha256': numeric_digest(np, new_x), 'new_y_FP64_sha256': numeric_digest(np, new_y), 'coverage': coverage,
              'new_ordered_keys': [r['key'] for r in new_rows], 'membership': membership, 'reused_secondary': reused,
              'all_memberships_and_reused_stream_checked_before_first_new_fit': True,
              'producer_compatibility': producer_audit})
        models = OUTPUT / 'models'; models.mkdir()
        streams, fit_records = {REUSED_SECONDARY: low}, []
        for name, _ in LEVELS:
            pred = np.full(2010, np.nan)
            for fold in range(5):
                part = membership[name][str(fold)]
                train, held = np.asarray(part['train'], dtype=np.int64), np.asarray(part['held_old2010'], dtype=np.int64)
                tr = [all_rows[int(i)] for i in train]
                w = core['weights'](tr)
                fits += 1
                model, = core['ridge_family'](x[train], y[train], w, 1, [part['alpha']])
                require(model['kind'] == 'ridge' and model['tail'] == {'cap': 1}, 'Unchanged single raw ridge; no tail reweighting')
                pred[held] = core['predict_raw'](model, old_x[held])
                path = models / f'{name}_fold{fold}.joblib'
                joblib.dump({'schema': 'natural-v5-primary512-stage2-raw-L15-fold-model-v1', 'level': name, 'outer_fold': fold,
                             'train_indices': train, 'held_old_indices': held, 'model': model}, path, compress=3)
                fit_records.append({'level': name, 'fold': fold, 'TRAIN_rows': len(train), 'TRAIN_contents': len({r['content_group'] for r in tr}),
                    'TRAIN_new_rows': sum(i >= 2010 for i in train), 'alpha': part['alpha'], 'alpha_over_N': part['alpha']/len(train),
                    'TRAIN_indices_sha256': numeric_digest(np, train), 'weight_sha256': numeric_digest(np, w),
                    'parameters_sha256': {k: numeric_digest(np, model[k]) for k in ('mean', 'sd', 'coef')}, 'intercept': model['intercept'],
                    'model': descriptor(path), 'TRAIN_only_scaler_and_weights': True, 'tail_cap': 1})
                print(json.dumps({'event': 'fixed_model_saved', 'level': name, 'outer_fold': fold, 'fits_completed': fits}), flush=True)
            require(np.isfinite(pred).all(), 'Every old held row receives exactly one finite raw prediction')
            streams[name] = pred
        require(fits == 5 and len(fit_records) == 5, 'Exactly five NEW fixed primary512 candidate fits, no secondary refits')
        reports = {name: {'natural': core['report'](old_y, p, rows), 'ten_gates': core['gates'](old_y, p, fixed, rows)} for name, p in streams.items()}
        high = streams[LEVELS[0][0]]
        contrasts = {'plus256_vs_incumbent': core['bootstrap'](old_y, low, fixed[CONTROLS[1]], rows),
                     'plus512_vs_incumbent': core['bootstrap'](old_y, high, fixed[CONTROLS[1]], rows),
                     'plus512_vs_plus256': core['bootstrap'](old_y, high, low, rows)}
        np.savez_compressed(OUTPUT / 'held_predictions.npz', **streams)
        write('fit_records.json', fit_records, core)
        summary = {'schema': 'natural-v5-primary512-stage2-development-result-v1', 'budget': BUDGET, 'fits_completed': fits,
            'stage_level': LEVELS[0][0], 'stage_role': 'sole_primary_all512', 'primary_level': LEVELS[0][0],
            'reused_secondary_level': REUSED_SECONDARY, 'reused_secondary_fits': 5,
            'total_unique_content_scale_fits': 10, 'secondary_refits_in_this_stage': 0,
            'lower_level_not_selectable': REUSED_SECONDARY, 'reports': reports, 'size_contrasts': contrasts,
            'control_reports': {n: core['report'](old_y, p, rows) for n, p in fixed.items()}, 'coverage': coverage,
            'primary_all_ten_gates_pass': reports[LEVELS[0][0]]['ten_gates']['all_pass'], 'development_only': True,
            'first256_models_and_predictions_reused_without_refit': reused,
            'already_seen_new1007_not_a_fresh_confirmation_set': True,
            'old2010_targets_folds_controls_gates_unchanged': True, 'producer_compatibility': producer_audit,
            'steering_eligible': False, 'goal_complete': False}
        for item in list(pins.values()):
            bind(item, pins)
        write('summary.json', summary, core)
        write('COMPLETE.json', {'status': 'completed_exact_primary512_remaining5fit_development', 'fits_completed': fits, 'root_fit_release_sha256': args.release_sha256,
              'artifacts': {name: descriptor(OUTPUT/name) for name in ('input_freeze.json', 'fit_records.json', 'held_predictions.npz', 'summary.json')},
              'models': [r['model'] for r in fit_records], 'reused_models': config['reused_first256']['models'],
              'new_fits_completed': 5, 'previous_fits_reused': 5, 'total_unique_fits': 10,
              'secondary_refits': 0, 'no_automatic_promotion': True, 'steering_eligible': False})
    except Exception as exc:
        write('ERROR.json', {'status': 'STOP_preserving_partial_evidence_no_resume', 'fits_started': fits, 'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
