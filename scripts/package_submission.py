from pathlib import Path
import zipfile,os
from meetingai.config import ROOT,DATA,ART
CODE=Path(__file__).resolve().parents[1]
EXCLUDE={'__pycache__','.pytest_cache','.venv','working','models','embeddings'}
def package(destination=None):
    target=Path(destination or ROOT/'MEETINGAI_STUDIO_FINAL.zip'); target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for root,sections in [(CODE,['meetingai','configs','notebooks','scripts','tests','.streamlit']), (ROOT,['data/manifests']), (ART.parent,[ART.name])]:
            for sec in sections:
                for p in (root/sec).rglob('*'):
                    if not p.is_file(): continue
                    # Judge exclusions on the path relative to its base folder. On Kaggle the absolute
                    # path starts with /kaggle/working, which would otherwise match EXCLUDE and drop every file.
                    rel=p.relative_to(root)
                    if EXCLUDE.intersection(rel.parts) or p.suffix in ('.pyc','.part','.tmp') or 'optimizer.pt'==p.name or 'scheduler.pt'==p.name or p.name=='rng_state.pth' or any(s.startswith(('checkpoint-','step-')) and s[5:].isdigit() if s.startswith('step-') else s.startswith('checkpoint-') for s in rel.parts) or p.name=='state.pt': continue
                    z.write(p,'MeetingAI_Studio/'+str(Path('artifacts')/p.relative_to(ART) if p.is_relative_to(ART) else p.relative_to(root)))
        for name in ('mirror_provenance.json','acquisition_sources.json'):
            f=DATA/name
            if f.exists(): z.write(f,'MeetingAI_Studio/data/'+name)
        for p in CODE.iterdir():
            if p.is_file() and p.suffix in ('.md','.txt','.cmd','.py','.json','.ipynb'): z.write(p,'MeetingAI_Studio/'+p.name)
    tmp.replace(target); return target
if __name__=='__main__': print(package())
