"""One-command local setup and launch. No paid APIs or administrator rights required."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT=Path(__file__).resolve().parent

def command(python,*args):
    subprocess.run([str(python),*map(str,args)],cwd=ROOT,check=True)

def env_python(folder):
    return folder/('Scripts/python.exe' if os.name=='nt' else 'bin/python')

def setup(gpu=False,kaggle=False):
    folder=ROOT/('.runtime' if kaggle else '.venv-gpu' if gpu else '.venv')
    python=env_python(folder)
    if not python.is_file(): venv.EnvBuilder(with_pip=True,system_site_packages=kaggle).create(folder)
    req=ROOT/('requirements-kaggle.txt' if kaggle else 'requirements-local.txt')
    signature=hashlib.sha256(req.read_bytes()+(ROOT/'requirements-kaggle.txt').read_bytes()+str((gpu,kaggle,sys.version)).encode()).hexdigest()
    marker=folder/'meetingai-setup.sha256'
    preflight=['-m','scripts.preflight','--kaggle' if kaggle else '--local']
    if marker.exists() and marker.read_text()==signature:
        if subprocess.run([str(python),*preflight],cwd=ROOT).returncode==0: return python
    if not kaggle:
        index='https://download.pytorch.org/whl/'+('cu126' if gpu else 'cpu')
        command(python,'-m','pip','install','--disable-pip-version-check','--index-url',index,'torch==2.7.1','torchaudio==2.7.1')
    args=['-m','pip','install','--disable-pip-version-check','--upgrade-strategy','only-if-needed']
    if kaggle:
        import importlib.metadata as md
        constraints=folder/'torch-constraints.txt'
        constraints.write_text('\n'.join(f'{p}=={md.version(p)}' for p in ('torch','torchaudio'))+'\n')
        args+=['-c',str(constraints)]
    command(python,*args,'-r',str(req))
    command(python,*preflight)
    if not kaggle: command(python,'-m','pip','check')
    marker.write_text(signature)
    return python

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',action='store_true'); parser.add_argument('--gradio',action='store_true'); parser.add_argument('--setup-only',action='store_true'); parser.add_argument('--no-install',action='store_true'); parser.add_argument('--port',type=int,default=8501)
    args=parser.parse_args()
    if not args.no_install and sys.version_info[:2] not in ((3,11),(3,12)):
        parser.error('Use Python 3.11 or 3.12 for the pinned local runtime (Windows: py -3.11 run.py).')
    os.chdir(ROOT); os.environ.setdefault('USE_TF','0'); os.environ.setdefault('USE_FLAX','0'); os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    python=Path(sys.executable) if args.no_install else setup(gpu=args.gpu)
    if args.setup_only: return
    if args.gradio: command(python,'gradio_app.py')
    else: command(python,'-m','streamlit','run','streamlit_app.py','--server.port',args.port,'--server.address','127.0.0.1')

if __name__=='__main__':
    try: main()
    except subprocess.CalledProcessError as exc:
        print(f'MeetingAI startup failed (exit {exc.returncode}). Review the error above; rerunning resumes setup.',file=sys.stderr)
        raise SystemExit(exc.returncode)
