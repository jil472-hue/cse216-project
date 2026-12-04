"""Metadata-only checks; no audio inference or numerical model experiments."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT, allowed_case, load, rows, safe_id, window_bounds
from corpus import normalize

class ProtocolTests(unittest.TestCase):
    def test_native_and_unsupported_language_are_distinct(self):
        reg=load(ROOT/'registry.json')['tts']
        zh={'split':'validation','language':'zh','text':'����������ӡ�'}
        en={'split':'validation','language':'en','text':'Please listen to this example.'}
        self.assertIsNone(allowed_case(zh,reg['vits_zh']))
        self.assertIsNone(allowed_case(en,reg['vits_en']))
        self.assertEqual(allowed_case(en,reg['vits_zh']),'unsupported_language')
        self.assertEqual(allowed_case(zh,reg['vits_en']),'unsupported_language')
    def test_test_and_sealed_never_implicitly_generate(self):
        spec={'supported_languages':['en']}
        for row in [{'split':'test'},{'split':'validation','sealed':True}]:
            self.assertEqual(allowed_case({**row,'language':'en','text':'Hello'},spec),'held_split')
    def test_mixed_label_is_not_intrasentential_truth(self):
        row=normalize({'text':'�Ƚ��͡�Then explain.','language':'mixed'},'train',0)
        self.assertEqual(row['switch_type'],'mixed_boundary_unverified')
    def test_prompt_or_script_is_not_verified_english(self):
        with self.assertRaisesRegex(ValueError,'review'):
            window_bounds({'english_start_s':0,'english_end_s':8},10)
    def test_crop_is_fixed_and_rejects_invalid_intervals(self):
        row={'english_verified':True,'english_start_s':1,'english_end_s':9}
        self.assertEqual(window_bounds(row,10),(1,7))
        for start,end in [(1,6),(-1,8),(1,11),(math.nan,9),(1,math.inf)]:
            with self.assertRaises(ValueError): window_bounds({**row,'english_start_s':start,'english_end_s':end},10)
    def test_generation_failure_cannot_be_scored(self):
        with self.assertRaisesRegex(ValueError,'upstream'):
            window_bounds({'status':'truncated'},10)
    def test_sealed_audio_cannot_be_scored(self):
        with self.assertRaisesRegex(ValueError,'held_split'):
            window_bounds({'split':'test','english_verified':True,'english_start_s':0,'english_end_s':9},10)
    def test_manifest_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.jsonl'; p.write_text('{"id":"a"}\n{"id":"a"}\n')
            with self.assertRaisesRegex(ValueError,'Duplicate'): rows(p)
    def test_ids_cannot_escape_output_directory(self):
        for name in ['../a','a/b','..','a\\b']:
            with self.assertRaises(ValueError): safe_id(name)
    def test_frozen_asset_identifiers(self):
        reg=load(ROOT/'registry.json')
        self.assertEqual(len(reg['hf']['accentcl']['checkpoint_sha256']),64)
        for s in reg['code'].values(): self.assertEqual(len(s['commit']),40)

if __name__=='__main__': unittest.main()
