"""Reassemble the original RWTH Deflate64 ZIP with byte-level verification."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
target=root/'M5BAT_04-2023_RAW.zip'
expected='10605d674dc84ea88af6f19f90da6b5dcedd011f1b158bdcfdb1344f7b41a2b2'
if target.exists():
    if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:
        raise SystemExit('Existing file has a different checksum. Move it before restoring.')
else:
    tmp=target.with_suffix('.partial')
    h=hashlib.sha256()
    with tmp.open('wb') as out:
        for i in range(33):
            block=(root/'raw'/f'{target.name}.part{i:03d}').read_bytes()
            out.write(block)
            h.update(block)
    if h.hexdigest()!=expected:
        tmp.unlink()
        raise SystemExit('Checksum mismatch. Check raw files against SHA256SUMS.')
    tmp.rename(target)
print('Verified',target)
