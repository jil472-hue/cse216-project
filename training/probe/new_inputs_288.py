def new_inputs(np, config, generation, folds, pins):
    records, features, targets, coverage = ([], [], [], [])
    for shard in config['new_shards']:
        index = shard['index']
        cases = read_rows(bind(generation['shards'][index]['cases'], pins))
        by_id = {c['id']: c for c in cases}
        attempts = read_rows(Path(shard['attempts']['path']))
        attempt_by_id = {a['id']: a for a in attempts}
        check = read(Path(shard['generation_check']['path']))
        require(len(cases) == len(by_id) == len(attempts) == len(attempt_by_id) == 384 and set(by_id) == set(attempt_by_id) and (len({c['content_group'] for c in cases}) == 96) and (Counter((c['condition'] for c in cases)) == dict.fromkeys(CONDITIONS, 96)) and (check['planned'] == check['attempted'] == 384) and (check['coverage_gate_passed'] is True) and (check['manifest_id_and_count_exact_match'] is True) and (check['all_statuses_known_and_consistent'] is True) and all((check['per_condition'][c]['planned'] == check['per_condition'][c]['attempted'] == 96 and check['per_condition'][c]['at_least_80pct'] is True for c in CONDITIONS)), 'Preserved full384-attempt denominator')
        for ident, attempt in attempt_by_id.items():
            require(attempt['case'] == attempt['input'] == by_id[ident] and attempt['status'] == attempt['generation_status'] and (attempt['status'] in ('ok', 'truncated', 'error')) and (attempt['run_config']['cases_sha256'] == generation['shards'][index]['cases']['sha256']) and (attempt['run_config']['max_new_tokens'] == 3072) and (attempt['run_config']['seed'] == 42) and (attempt['run_config']['decoder_seed'] == 43), 'Exact frozen single-attempt source/config')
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
        require(read(auxiliary['dataset/config.json']) == cfg and read(auxiliary['dataset/status.json'])['dataset_npz_sha256'] == shard['dataset_npz']['sha256'] and (readout['planned'] == 384) and (readout['coverage_passed'] is True) and (readout['dataset_npz'] == shard['dataset_npz']) and (readout['dataset_metadata'] == shard['dataset_json']) and (readout['scoring_config'] == done['completed_artifacts']['dataset/config.json']), 'Actual completed readout/config/status agree')
        expected = {'target': TARGET, 'feature_seconds': 2.0, 'minimum_feature_seconds': 2.0, 'forecast_gap_seconds': 0.5, 'target_seconds': 6.0, 'mixed_extra_trim_seconds': 1.0, 'max_anchors': 1, 'exclude_mixed': False, 'class_gate': None, 'confidence_gate': None, 'human_severity_ground_truth': False}
        require(all((cfg.get(k) == v for k, v in expected.items())) and cfg['manifest'] == shard['attempts']['path'] and (cfg['manifest_sha256'] == shard['attempts']['sha256']) and (cfg['language_audit'] == str(auxiliary['acoustic_audit/acoustic_language.json'])) and (cfg['language_audit_sha256'] == done['completed_artifacts']['acoustic_audit/acoustic_language.json']['sha256']) and (cfg['feature_version'] == 'talker-all24-compact25-v1') and (cfg['checkpoint_sha256'] == 'f4db857f696323d8a6c71073fff734c81dee33267a393b50c795f12ca9f86c93') and (cfg['builder_sha256'] == ('7503c528bd4881d3c3dc691df5838090f532039123b4e8d78d3b8f1be6700463' if index == 3 else '7f7c98ef287dd5ea4ad50dabc730f6bdb297f678610f916ad2a6ac22378b58b3')) and (cfg['scorer_source_sha256'] == '0d46c618a6b5f4ad1018cf6393f47908c7619556eb36a7452806aa4db8b9e00b') and (cfg['prepared_metadata_sha256'] == ('56cbe6d5fc0a7e6fa624c2d68421f4895461f915a5c58307b6fd9224a10632e9' if index == 3 else '15b4908b0bd6ed7947b5ba29d9cafc6210015c84c1c82b93b2e777008f130450')) and (metadata['npz_path'] == shard['dataset_npz']['path']) and (metadata['npz_sha256'] == shard['dataset_npz']['sha256']), 'Unchanged teacher/canonical compact-mean builder and immutable dataset')
        with np.load(bind(shard['dataset_npz'], pins), allow_pickle=False) as archive:
            require(set(archive.files) == {'X', 'y', 'layers', 'split', 'content_group', 'record_key'}, 'Exact TRAIN dataset archive fields')
            x, y = (archive['X'].copy(), archive['y'].copy())
            layers, splits, groups, keys = (archive[k].copy() for k in ('layers', 'split', 'content_group', 'record_key'))
        rows = metadata['records']
        require(x.dtype == y.dtype == np.float32 and x.shape == (len(rows), 24, 896) and (y.shape == (len(rows),)) and np.array_equal(layers, np.arange(24)) and np.isfinite(x).all() and np.isfinite(y).all() and np.all((y >= 0) & (y <= 1)) and (len({r['id'] for r in rows}) == len(rows)), 'Finite canonical FP32 one-anchor-per-case dataset')
        for i, row in enumerate(rows):
            case, attempt = (by_id[row['id']], attempt_by_id[row['id']])
            require(row['row_index'] == i and row['key'] == str(keys[i]) and (row['content_group'] == str(groups[i]) == case['content_group']) and (row['split'] == str(splits[i]) == 'train') and all((row.get(k) == case.get(k) for k in ('condition', 'task', 'source_text_ids', 'english_target_text', 'input_context_id'))) and (float(row['y']) == float(row['probabilities']['chinese'])) and (np.float32(row['y']) == y[i]) and (len(row['probabilities']) == 7) and (row['target_name'] == TARGET) and (attempt['status'] == 'ok') and (row['features_sha256'] == attempt['artifact_sha256']['features.npz']) and (row['output_audio_sha256'] == attempt['output_audio_sha256']), 'New row/canonical target/source ownership')
            capture = attempt['raw_l15_capture_details']
            require(capture['same_original_forward_pass_as_saved_waveform'] is True and capture['pooled_window_means_byte_equal'] is True and (capture['no_replay_or_steering'] is True) and (capture['layer'] == 15), 'Original-forward canonical compact capture provenance')
            fs, fe, ts, te = (float(row[k]) for k in ('feature_start_s', 'feature_end_s', 'target_start_s', 'target_end_s'))
            require(abs(fe - fs - 2) <= 1e-07 and abs(ts - fe - 0.5) <= 1e-07 and (abs(te - ts - 6) <= 1e-07) and (abs(float(row['anchor_s']) - fe) <= 1e-07) and (row['feature_state_count'] == 100) and (len(row['feature_window_indices']) == 4) and np.all(np.diff(row['feature_window_indices']) == 1) and (row['feature_available_by_anchor'] is True) and (row['sample_rate'] == 24000) and (row['target_start_sample'] == round(ts * 24000)) and (row['target_end_sample_exclusive'] == round(te * 24000)) and (fs >= float(row['language_scope']['start_s']) - 1e-07) and (te <= float(row['language_scope']['end_s']) + 1e-07), 'Original past100-state/0.5gap/future6s causal boundaries')
            group = row['content_group']
            ordinal = int(group.rsplit('_', 1)[1])
            require(group == f'natural_v6_288_train_{ordinal:03d}' and ordinal // 96 == index, 'Frozen content ordinal/shard')
            records.append({**row, 'fold': folds['content_group_to_fold'][group], 'source_component': group, 'recording_key': row['id'], 'is_original': False, 'is_originalA': False, 'new_content_index': ordinal})
            features.append(x[i, 15].astype(np.float64))
            targets.append(float(y[i]))
        scored = Counter((r['condition'] for r in rows))
        require(5 * len(rows) >= 4 * 384 and all((5 * scored[c] >= 4 * 96 for c in CONDITIONS)), 'Unchanged scored overall/per-condition80percent coverage')
        coverage.append({'shard': index, 'planned_contents': 96, 'planned_attempts': 384, 'admitted_rows': len(rows), 'admitted_contents': len({r['content_group'] for r in rows}), 'by_condition': dict(scored), 'exclusions': metadata['exclusions']})
    order = sorted(range(len(records)), key=lambda i: (records[i]['new_content_index'], CONDITIONS.index(records[i]['condition'])))
    return ([records[i] for i in order], np.stack([features[i] for i in order]), np.asarray([targets[i] for i in order]), coverage)