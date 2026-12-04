"""Download model assets on the runner; record immutable revisions and byte hashes.

No model loading/inference. Existing assets are never overwritten.
"""
import argparse
import subprocess
import shutil
import tarfile
import urllib.request
from pathlib import Path
from common import ROOT, digest, dump, load

def safe_extract(archive, destination):
    with tarfile.open(archive, 'r:bz2') as tf:
        for m in tf.getmembers():
            target = (destination/m.name).resolve()
            if not target.is_relative_to(destination.resolve()) or not (m.isfile() or m.isdir()):
                raise ValueError(f'Unsafe archive member: {m.name}')
        for m in tf.getmembers():
            target=(destination/m.name).resolve()
            if m.isdir(): target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with tf.extractfile(m) as source, target.open('xb') as sink:
                    shutil.copyfileobj(source,sink)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='assets')
    ap.add_argument('--tts', action='store_true'); ap.add_argument('--detectors', action='store_true')
    a = ap.parse_args(); root = Path(a.out).resolve(); root.mkdir(parents=True, exist_ok=False)
    reg = load(ROOT/'registry.json'); lock = {'tts': {}, 'hf': {}, 'code': {}}
    # The evolving lock persists partial downloads too; do not erase failed attempts.
    def save(): dump(root/'LOCK.json', lock)
    save()
    if a.tts:
        for alias, spec in reg['tts'].items():
            archive = root/(spec['directory']+'.tar.bz2')
            urllib.request.urlretrieve(spec['url'], archive)
            if digest(archive)!=spec['archive_sha256']:
                raise ValueError('Archive differs from the checked SSRDE trial; keep evidence and inspect before replacing')
            safe_extract(archive, root)
            folder = root/spec['directory']
            lock['tts'][alias] = {'directory': str(folder), 'url': spec['url'],
                'archive_sha256': digest(archive),
                'files': {str(f.relative_to(folder)): digest(f) for f in folder.rglob('*') if f.is_file()}}
            save()
    if a.detectors:
        from huggingface_hub import HfApi, snapshot_download, hf_hub_download
        api = HfApi()
        for alias, spec in reg['code'].items():
            folder = root/(alias+'_code')
            subprocess.run(['git','clone',spec['url'],str(folder)], check=True)
            subprocess.run(['git','-C',str(folder),'checkout','--detach',spec['commit']], check=True)
            lock['code'][alias] = {'path': str(folder), **spec}; save()
        for alias, spec in reg['hf'].items():
            revision = spec.get('revision') or api.model_info(spec['repo']).sha
            if alias == 'accentcl':
                p = Path(hf_hub_download(spec['repo'], spec['filename'], revision=revision))
                if digest(p) != spec['checkpoint_sha256']:
                    raise ValueError('AccentCL checkpoint differs from the frozen study; do not silently substitute')
                entry = {'path': str(p), 'revision': revision, 'sha256': digest(p)}
            else:
                patterns = ['*.json','*.safetensors','pytorch_model.bin']
                if spec.get('metadata_only'): patterns = ['config.json','preprocessor_config.json']
                p = Path(snapshot_download(spec['repo'], revision=revision, allow_patterns=patterns))
                entry = {'path': str(p), 'revision': revision,
                         'files': {str(f.relative_to(p)): digest(f) for f in p.rglob('*') if f.is_file()}}
            lock['hf'][alias] = {'repo': spec['repo'], **entry}; save()
    print(root/'LOCK.json')

if __name__ == '__main__': main()
