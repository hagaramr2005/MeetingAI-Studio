import json,zipfile
from pathlib import Path
import numpy as np
from meetingai.asr.kaggle_train import batches,mask_labels,latest,save_directory
from meetingai.dataset import kaggle_data
from meetingai.config import digest

def test_deterministic_batches_complete():
    a=batches(list(range(43)),4); b=batches(list(range(43)),4)
    assert a==b and sorted(sum(a,[]))==list(range(43)) and len(a[-1])==3

def test_labels_actual_training_helper():
    import torch
    ids=torch.tensor([[1,2,3],[1,2,0]])
    mask=torch.tensor([[1,1,1],[1,1,0]])
    assert mask_labels(ids,mask,1).tolist()==[[2,3],[2,-100]]

def test_checkpoint_atomic_and_corrupt(tmp_path):
    def writer(p):
        names=['state.pt','adapter_model.safetensors','adapter_config.json']
        for n in names: (p/n).write_bytes(b'fixture')
        (p/'COMPLETE.json').write_text(json.dumps({n:digest(p/n) for n in names}))
    save_directory(tmp_path/'step-000001',writer)
    save_directory(tmp_path/'step-000002',writer)
    (tmp_path/'step-000002'/'state.pt').write_bytes(b'corrupt')
    assert latest(tmp_path)==tmp_path/'step-000001'

def test_reuse_transfer(tmp_path,monkeypatch):
    source=tmp_path/'inputs'; source.mkdir(); data=tmp_path/'data'; monkeypatch.setattr(kaggle_data,'DATA',data)
    with zipfile.ZipFile(source/'ami_transfer.zip','w') as z:
        z.writestr('audio/ES2002a.Mix-Headset.wav',b'fixture')
        z.writestr('annotations/words/ES2002a.A.words.xml',b'<root/>')
        z.writestr('audio/IB4001a.Mix-Headset.wav',b'not allowed')
        z.writestr('../../danger.py',b'ignored')
    kaggle_data.reuse(source)
    assert (data/'audio/ES2002a.Mix-Headset.wav').read_bytes()==b'fixture'
    assert (data/'annotations/words/ES2002a.A.words.xml').exists()
    assert not (data/'audio/IB4001a.Mix-Headset.wav').exists() and not (tmp_path/'danger.py').exists()
    (data/'audio/ES2002a.Mix-Headset.wav').write_bytes(b'preserve')
    kaggle_data.reuse(source)
    assert (data/'audio/ES2002a.Mix-Headset.wav').read_bytes()==b'preserve'

def test_checkpoint_partial_not_used(tmp_path):
    (tmp_path/'step-000001.partial').mkdir()
    assert latest(tmp_path) is None


def test_audio_url_layout():
    from meetingai.dataset.download import audio_urls
    assert audio_urls('ES2002a.Mix-Headset.wav')[0].endswith('/amicorpus/ES2002a/audio/ES2002a.Mix-Headset.wav')

def test_archives_survive_working_in_absolute_path(tmp_path,monkeypatch):
    # Kaggle's absolute path is /kaggle/working/...; exclusion rules must only look below the base folder.
    root=tmp_path/'working'/'MeetingAI_Kaggle'; art=root/'artifacts'
    adapter=art/'checkpoints'/'colab_efficient'/'final_adapter'; adapter.mkdir(parents=True)
    (adapter/'adapter_model.safetensors').write_bytes(b'x')
    (art/'metrics').mkdir(); (art/'metrics'/'evaluation.json').write_text('{}')
    (art/'models').mkdir(); (art/'models'/'cache.bin').write_bytes(b'x')
    (root/'data'/'manifests').mkdir(parents=True); (root/'data'/'manifests'/'train_manifest.csv').write_text('a')
    (root/'meetingai').mkdir(); (root/'meetingai'/'x.py').write_text('x=1')
    from scripts import kaggle_run, package_submission as ps
    monkeypatch.setattr(kaggle_run,'ROOT',root); monkeypatch.setattr(kaggle_run,'ART',art)
    recovery=zipfile.ZipFile(kaggle_run.recovery_zip()).namelist()
    assert 'artifacts/metrics/evaluation.json' in recovery
    assert 'artifacts/checkpoints/colab_efficient/final_adapter/adapter_model.safetensors' in recovery
    assert not any('models/' in n for n in recovery)
    for name,value in (('ROOT',root),('DATA',root/'data'),('ART',art),('CODE',root)): monkeypatch.setattr(ps,name,value)
    names=zipfile.ZipFile(ps.package(tmp_path/'out'/'laptop.zip')).namelist()
    for expected in ('MeetingAI_Studio/artifacts/metrics/evaluation.json','MeetingAI_Studio/artifacts/checkpoints/colab_efficient/final_adapter/adapter_model.safetensors','MeetingAI_Studio/meetingai/x.py','MeetingAI_Studio/data/manifests/train_manifest.csv'):
        assert expected in names, expected
    assert not any('models/' in n for n in names)
