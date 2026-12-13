"""Reassemble the existing M5BAT parts, verify inputs and derive SPARC profiles."""
from pathlib import Path
import hashlib
import sys
import urllib.request
import subprocess

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
URL = 'https://raw.githubusercontent.com/3ssawy/BESS-Profiles/39060b9d7116ab08e36a8e0f32f1641e6f0aacd2/BESS_PP%20-%201%20year.csv'
ZIP_HASH = '10605d674dc84ea88af6f19f90da6b5dcedd011f1b158bdcfdb1344f7b41a2b2'
CSV_HASH = '53815f254c1bccd0c60bdfaf9ffb2d927f6ac44e689a32a55af429e3fed56758'

def verified(target, expected, provider):
    data = target.read_bytes() if target.exists() else provider()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Checksum failed for {target}. Check the source files.')
    if not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
    print('Verified',target.name,flush=True)

def archive():
    pieces = sorted((ROOT.parent/'M5BAT_2023_04'/'raw').glob('M5BAT_04-2023_RAW.zip.part*'))
    if not pieces:
        raise FileNotFoundError('Provide data/M5BAT_04-2023_RAW.zip or check out the sibling M5BAT directory.')
    return b''.join(p.read_bytes() for p in pieces)

def profile():
    with urllib.request.urlopen(URL,timeout=60) as f:
        return f.read()

if __name__ == '__main__':
    verified(DATA/'M5BAT_04-2023_RAW.zip',ZIP_HASH,archive)
    verified(DATA/'isgt_profiles'/'BESS_PP_2024_15min.csv',CSV_HASH,profile)
    subprocess.run([sys.executable,str(ROOT/'code'/'prepare_inputs.py'),'--unscaled'],check=True)
