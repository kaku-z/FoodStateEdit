"""Finite CPU-only tail for paper_collect14. No SSH or generator entry point."""
import os,sys,subprocess,time
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'outputs/pickup_paper_20261214'
stages={'ct14l':['ranges ltx ltx1'],
        'p14w':['contour vace vace1','parallax vace vace1','shape_cards cropsAll ltx vace'],
        'ct14v':['ranges both both1'],
        'ct14h':['ranges all all1']}
_,version,first=sys.argv
assert __debug__ and ROOT==Path.cwd() and version.isalnum()
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_CACHE_DIR=str(ROOT/'outputs/pickup_transfer_20261213/jit'),
                  PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
log=D/('paper_collect_'+version+'.log')
err=log.with_suffix('.err')
assert log.is_file() and err.is_file()
def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')
for k in list(stages)[list(stages).index(first):]:
    print(stamp(),'await',k,flush=True)
    message=' done '+k if k!='ct14h' else ' collected 406 clips and 406 tracks'
    while not any(row.endswith(message) for row in log.read_text(encoding='utf-8').splitlines()):
        assert 'Traceback (most recent call last)' not in err.read_text(encoding='utf-8'),err
        assert time.time()-log.stat().st_mtime<18*3600,log
        time.sleep(20)
    for spec in stages[k]:
        script,*args=spec.split()
        print(stamp(),spec,flush=True)
        subprocess.run([sys.executable,'-Bu','scripts/paper_'+script+'14.py',*args],check=True)
    print(stamp(),'done',k,flush=True)
print(stamp(),'finished paper observations',flush=True)
