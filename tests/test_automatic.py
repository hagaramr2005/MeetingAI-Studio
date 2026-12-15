import json
from scripts import kaggle_run as r

def test_absent_data(tmp_path, monkeypatch):
    monkeypatch.setattr(r, 'DATA', tmp_path)
    assert not r.ready_data()

def test_incomplete_training(tmp_path, monkeypatch):
    monkeypatch.setattr(r, 'ART', tmp_path)
    p = tmp_path/'checkpoints'/'colab_efficient'; p.mkdir(parents=True)
    (p/'training_status.json').write_text(json.dumps({'complete': True}))
    from meetingai.asr.kaggle_train import latest
    assert latest(p) is None

def test_bad_json(tmp_path):
    p = tmp_path/'state.json'; p.write_text('broken')
    assert r.read(p) == {}
