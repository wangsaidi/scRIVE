"""GR1 technical assay dictionary, pinned before any method scores.
Read only the printed channel names at setup. Restrict the ADT input view to
non-control surface antibodies, as required by the locked protocol. RNA untouched.
"""
import sys
from core import BASE, PRIV, RESULT, digest, save, read, require, lock, now
import numpy as np
import outcomes,run
manifest=BASE/'assay_receipt.json'
raw=PRIV/'input'/'protein.sealed.features.txt'
controls=['PROT-RatIgG1kiso','PROT-RatIgG2akiso','PROT-ArmenianHamsterIgGiso','PROT-RatIgG2bkIso',
          'PROT-IgG2bkiso','PROT-IgG2akiso','PROT-IgG1kiso']
probes=['PROT-S1probe']
original=outcomes.matrix
def panel(key,n):
    x,channels=original(key,n)
    if key!='protein.sealed':return x,channels
    require(read(RESULT/'primary_gate.json')['allow_protein'],'molecular gate not open')
    keep=~np.isin(channels,controls+probes)
    return x[:,keep],channels[keep]
def main():
    col=raw.read_text().splitlines()
    require(len(set(col))==len(col) and set(controls+probes)<=set(col),'channel mismatch')
    io=read(BASE/'io_receipt.json')
    require(io['adapter']==digest(BASE/'prepare_aliases.py'),'label adapter changed')
    record=dict(protocol=lock(),label_receipt=digest(BASE/'io_receipt.json'),reader=digest(__file__),channels_sha256=digest(raw),
            n_input=len(col),excluded_isotypes=controls,excluded_probes=probes,n_allowed=len(col)-len(controls+probes),
            reason='Exact channel spelling includes an unnumbered IgG isotype and a probe. Apply the locked surface-only policy, no use of intensities or outcomes.')
    if '--seal' in sys.argv:
        require(not RESULT.exists() and not manifest.exists(),'must precede all scores')
        save(manifest,dict(utc=now(),**record))
        print(record)
        return
    history=read(manifest)
    history.pop('utc')
    require(history==record,'technical manifest changed')
    outcomes.matrix=panel
    try:run.main()
    except Exception as exc:
        run.stage('technical or applicability stop',message=str(exc))
        raise
if __name__=='__main__':main()
