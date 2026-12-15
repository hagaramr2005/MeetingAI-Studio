# MeetingAI Studio — retraining edition
Alexandria National University | Speech Recognition Final Project

## Kaggle — single notebook
Import `MeetingAI_RETRAIN_KAGGLE.ipynb` into Kaggle, enable Internet and select a GPU (T4 is suitable). Run All. The notebook embeds the project source. It reuses valid AMI files/manifests in `/kaggle/working/MeetingAI_Kaggle/data` if retained by the current session, or downloads the missing files. Old experiment artifacts are not used: the new experiment is isolated in `artifacts_retrain`. The original project ZIP remains separate. The optional `DATA_ONLY=True` prepares data on CPU; use a GPU for training. A private AMI transfer archive may be attached to avoid repeat downloads. The official source is attempted first; the documented mirror fallback is not verified byte-for-byte against the official source. Obtain instructor approval if using it.

The actual training is decoder query/value LoRA on Whisper-small.en (rank 8, effective batch 16, one epoch, LR 2e-5), from fresh pretrained weights. Two smoke steps test checkpoint resume first. Full validation selects midpoint or final checkpoint by aggregate WER on eight complete validation meetings, with a baseline validation result for context. Both validation and held-out test use the same reference-free VAD, up-to-15-second chunks and greedy text-only decoding, instead of selecting on clean short clips and testing with timestamp decoding. The new WER is not guaranteed to improve. Previous held-out results are already known, so the same fixed test split is not an independent new external replication. Do not tune again on test results.

English timestamp boundaries are approximate VAD chunk boundaries; a dominant predicted speaker is assigned to each chunk, not to each word. Speaker evaluation uses ECAPA/K-means with a known four-speaker count, excludes reference overlap, and reports agreement and DER. Overlapping speech is not separated. Optional multilingual mode remains separate from the English benchmark.

## Downloads and recovery
Download `MEETINGAI_RETRAIN_LAPTOP.zip` and `meetingai_retrain_recovery.zip` from `/kaggle/working` after completion. Recovery archives are also generated after optimizer training, on graceful budget stops, and on caught errors. Attach your own new recovery archive as input and run again with the same settings and dependencies. If your AMI recordings were not retained, attach those too or allow download. Kaggle limits and external downloads cannot be guaranteed. Do not close a session before downloading needed files. Keep the old experiment ZIP as a comparison record.

## Local Windows app
Extract the laptop ZIP. Use Python 3.11 and double-click `START_GPU_WINDOWS.cmd` (NVIDIA CUDA) or `START_WINDOWS.cmd` (CPU). First use downloads the pretrained Whisper and ECAPA weights; the trained LoRA adapter is included after real training. No live Kaggle connection is required. Use the Model Evaluation tab to view the actual benchmark. A consented team meeting recording and real GUI demonstration are still required, and fill in team names/IDs yourself.

## Verification limits
The source was statically checked and local software tests were attempted. No Kaggle GPU or downloaded AMI audio/model weights are available in the authoring environment, so new training, WER, full runtime, and local browser behavior are not claimed. No old or fabricated metrics are embedded. The generated notebook must be executed on Kaggle.
