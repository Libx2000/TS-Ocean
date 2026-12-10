"""Verify published file hashes without model loading or a network request."""
from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]

def verify(root):
    root=root.resolve();manifest=json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))
    for record in manifest['files']:
        p=(root/record['path']).resolve()
        if root not in p.parents or p.is_symlink():raise ValueError('Manifest path outside the release')
        if not p.is_file() or p.stat().st_size!=record['bytes']:raise ValueError('Missing/changed size: '+record['path'])
        if hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Changed hash: '+record['path'])
    print(f'{root.name}: {len(manifest["files"])} files verified')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path);a=p.parse_args()
    verify(ROOT)
    if a.data:verify(a.data)
if __name__=='__main__':main()
