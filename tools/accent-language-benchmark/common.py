"""Metadata/identity helpers. Importing this module never loads a model."""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def rows(path):
    p = Path(path)
    if p.suffix == '.json':
        value = load(p)
        if not isinstance(value, list):
            raise ValueError('Expected JSON array or JSONL')
    else:
        value = [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    ids = [str(r['id']) for r in value]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate IDs in manifest')
    return value

def append(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()

def safe_id(value):
    value = str(value)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', value) or value in {'.', '..'}:
        raise ValueError('IDs must be safe filename stems')
    return value

def language_from_text(text):
    """Script diagnostic only: Latin words need not be English; not acoustic LID."""
    zh = bool(re.search(r'[\u3400-\u9fff]', text))
    latin = bool(re.search(r'[A-Za-z]', text))
    return 'mixed' if zh and latin else 'zh' if zh else 'en' if latin else 'unknown'

def allowed_case(row, spec):
    if row.get('split') not in {'train', 'validation', 'val'} or row.get('sealed', False):
        return 'held_split'
    if row.get('language') not in spec['supported_languages']:
        return 'unsupported_language'
    # Official labels and script must agree for a supported monolingual reading.
    script = language_from_text(row.get('text', ''))
    if script != row['language']:
        return 'language_label_requires_review'
    return None

def window_bounds(row, duration):
    if row.get('sealed', False) or row.get('split') == 'test':
        raise ValueError('held_split')
    if row.get('status', 'ok') not in {'ok', 'scored'}:
        raise ValueError('upstream_failure_or_skip')
    if row.get('english_verified') is not True:
        raise ValueError('english_interval_needs_review')
    start, end = float(row['english_start_s']), float(row['english_end_s'])
    if not all(math.isfinite(v) for v in (start, end, duration)):
        raise ValueError('nonfinite_interval')
    if not 0 <= start < end <= duration + 1e-6:
        raise ValueError('invalid_interval')
    if end - start < 6 - 1e-6:
        raise ValueError('less_than_six_seconds_of_contiguous_English')
    return start, start + 6  # deterministic; never optimize a crop by accent score
