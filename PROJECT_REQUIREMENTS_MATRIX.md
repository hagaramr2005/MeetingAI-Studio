# Assignment requirement mapping
Implementation and software tests are distinct from experiment completion.

| Requirement | Implementation | Evidence / output | Status in build environment |
|---|---|---|---|
| 60 AMI WAVs, fixed 44/8/8 | dataset/kaggle_data.py, splits.py | inventory, split_ids.json, acquisition_sources.json | split tested; acquisition pending Kaggle |
| Parse AMI XML, non-overlap clips up to 30s | dataset/ami_parser.py, prepare.py | manifests, rejected_segments.csv | fixture tested; real preprocessing pending |
| 16 kHz mono, framing, features | audio/processing.py, features.py | signal plots | software tested |
| Energy-based VAD | audio/vad.py | speech timeline | software tested |
| Whisper-small.en baseline | asr/whisper_engine.py | per-meeting predictions | actual model execution pending |
| Whisper LoRA, labels, training, best validation WER | asr/kaggle_train.py | training_status.json, final_adapter, validation_predictions.json | label/recovery-file logic tested; GPU training pending |
| Frozen ECAPA, normalized embeddings, K-means | diarization/ | speaker turns | clustering tested; actual embeddings pending |
| Timestamp alignment | alignment/transcript_alignment.py | speaker transcript | software tested |
| Held-out WER and processing time | evaluation/benchmark.py, asr_metrics.py | evaluation.json | scoring tests; real benchmark pending |
| Label-matched speaker agreement | evaluation/speaker_metrics.py | speaker metrics | software tested; real benchmark pending |
| Upload/playback/search/export and features | streamlit_app.py, ui/ | TXT/JSON and plots | helper tests; Streamlit browser execution pending |
| Auto Language bonus | asr/multilingual.py | language-labelled transcripts | software tests; actual model execution pending |
| Consented meeting demo | local Streamlit application | team recording and real transcript | pending recording |
| Team roles, dependencies, execution | TEAM_RESPONSIBILITIES.md, README.md | complete names/IDs manually | template only |
