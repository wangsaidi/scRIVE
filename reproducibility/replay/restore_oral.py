"""Rebuild the historical C19 metadata schedule from the exact public H5AD."""
from pathlib import Path
import sys, argparse, csv, io, hashlib, json
from check_files import check
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5ad",type=Path)
    source=parser.parse_args().h5ad.resolve(strict=True)
    check()
    root=Path(__file__).resolve().parent
    q=root/'Publication/paper/submission/scrive_open_world_q1_v1/p43_fresh_external_validation_oral_v1'
    sys.path.insert(0,str(q/'scripts'))
    import audit_c19_schema_v1 as schema
    cfg=json.loads(schema.CONFIG.read_bytes())
    receipt=json.loads((q/'artifacts/source_download_v1/datasets/C19.json').read_bytes())
    schema.base.ROOT=source.parent
    _,schedule,_,_=schema.base.audit_one('C19',cfg['datasets']['C19'],dict(receipt,relative_path=source.name),cfg)
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=list(schedule[0]),delimiter='\t')
    writer.writeheader()
    writer.writerows(schedule)
    payload=buffer.getvalue().encode('utf-8')
    rel='artifacts/source_schema_audit_v1/donor_schedule.tsv'
    expected=json.loads((q/'locks/execution_pipeline_lock_v1.json').read_bytes())['locked_file_hashes'][rel]
    if hashlib.sha256(payload).hexdigest()!=expected:
        raise ValueError('The reconstructed schedule differs from the frozen schedule.')
    target=q/rel
    if target.exists():
        if target.read_bytes()!=payload:
            raise FileExistsError('Conflicting local schedule. Use a clean extraction.')
    else:
        with target.open('xb') as out:
            out.write(payload)
    import run_c19_label_free_selector_v1 as selector
    selector.verify_lock()
    print('P43: restored donor schedule. All 53 files passed original execution verification.')
if __name__=='__main__':
    main()

