"""Inventory ASCEND metadata or the previous project's saved INVENTORY.json.

Metadata only. Official mixed labels do not establish sentence boundaries.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path
from common import append, digest, dump, language_from_text, load

def read_source(path):
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))
    value = load(path)
    if not isinstance(value, list):
        raise ValueError('Raw metadata JSON must be an array')
    return value

def normalize(raw, split, index):
    text = raw.get('text', raw.get('transcription', '')) or ''
    lang = raw.get('language', 'unknown')
    return {'id': f'ascend_{split}_{index:05d}', 'split': split, 'text': text,
            'language': lang, 'script_diagnostic': language_from_text(text),
            'switch_type': 'mixed_boundary_unverified' if lang == 'mixed' else 'monolingual' if lang in {'zh','en'} else 'unknown',
            'filename': Path(str(raw.get('filename', raw.get('file_name', ''))).replace('\\', '/')).name,
            'speaker_id': raw.get('speaker', raw.get('original_speaker_id')),
            'session_id': raw.get('session', raw.get('session_id')),
            'sealed': split == 'test', 'role': 'human_source_not_model_response'}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory', help='Existing full metadata INVENTORY.json')
    ap.add_argument('--train'); ap.add_argument('--validation'); ap.add_argument('--test')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    records, sources = [], []
    if args.inventory:
        inv = load(args.inventory)
        sources.append({'kind': 'saved_inventory', 'sha256': digest(args.inventory)})
        for u in inv['source_utterances']:
            for r in u['source_records']:
                records.append(normalize(r, r['split'], int(r['input_row_index'])))
        adjacent = inv.get('adjacent_pure_language_contexts', [])
        # Export IDs/metadata only; contexts can overlap and are not extra independent contents.
        dump(out/'adjacent_candidates.json', [
            {k: c.get(k) for k in ('id','direction','source_splits','sentence_boundary_status','source_gap_s','warnings')}
            for c in adjacent])
    else:
        for split in ('train','validation','test'):
            path = getattr(args, split)
            if path:
                sources.append({'split': split, 'sha256': digest(path)})
                records.extend(normalize(r, split, i) for i,r in enumerate(read_source(Path(path))))
    if not records:
        raise ValueError('No metadata supplied')
    ids = [r['id'] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate source row identities')
    for split in sorted({r['split'] for r in records}):
        with (out/f'{split}.jsonl').open('x', encoding='utf-8') as stream:
            for r in records:
                if r['split'] == split: append(stream, r)
    dump(out/'counts.json', {'sources': sources, 'by_split': {
        s: dict(Counter(r['language'] for r in records if r['split'] == s))
        for s in sorted({r['split'] for r in records})},
        'warning': 'mixed is not verified intra-sentential; adjacent pairs are not verified inter-sentential; test remains sealed'})

if __name__ == '__main__': main()
