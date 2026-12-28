from pathlib import Path
import sys, os, subprocess, shutil
ROOT=Path(__file__).resolve().parent
plots=dict(zip(['2','3','4','5','6','7','S1'],["GR_Figure2_AD11/Integrated/draw.py","GR_Figure3_AD11/Original_layout/draw.py","GR_Figure4_AD11/V2/layout.py","GR_Figure5_AD11/Original_layout/layout.py","GR_Figure6_AD11/draw.py","GR_Figure7_AD11/draw.py","GR_FigureS1_AD11/draw.py"]))
plots.update({'S'+str(n):'GR_Supplement_AD11/s%d.py'%n for n in range(2,7)})
def run(n):
    file=ROOT/plots[n]
    (file.parent/'metadata').mkdir(exist_ok=True)
    env=dict(os.environ,PLATE=n,PYTHONPATH=str(ROOT),MPLBACKEND='Agg')
    result=subprocess.run([sys.executable,'-B','-X','utf8',str(file)],env=env,cwd=ROOT,capture_output=True,text=True,encoding='utf8')
    if result.returncode:
        print(n,result.stderr[-670:],flush=True)
        return False
    path=file.parent/('Figure'+n if n.startswith('S') and n!='S1' else '')/('Figure'+n+'.pdf')
    shutil.copyfile(path,ROOT/'output'/path.name)
    print(n,'OK',flush=True);return True
if __name__=='__main__':
    (ROOT/'output').mkdir(exist_ok=True)
    chosen=sys.argv[1:] or list(plots)
    if not all([run(n) for n in chosen]):sys.exit(1)
