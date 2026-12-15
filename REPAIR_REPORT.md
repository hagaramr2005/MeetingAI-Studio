# Repair and verification report

The uploaded source and notebook were audited and rebuilt as one consistent source release. The source ZIP does not include AMI recordings or pretrained/fine-tuned model weights.

## Main changes
- Fixed critical archive exclusion logic: the absolute path `/kaggle/working` previously excluded all source and recovery files. Relative paths are now checked, archives are validated and temporary files/model caches are excluded.
- Added independent Python environments and a single local `run.py`, with Windows launchers. Kaggle retains its existing Torch/TorchAudio and installs application dependencies in a separate venv. Main model packages are pinned; scientific dependencies use compatible ranges, not a fully resolved transitive lock.
- Added import/version preflight, actual automated tests before acquisition, and consistent notebook source materialization.
- Added time-budget checks to training/validation/held-out inference and periodic recovery snapshots; verified final adapter SHA-256 before skipping training. A forced session termination can still lose unsaved files. A previously created recovery archive from the older training protocol is not interchangeable with this release.
- Hardened WAV download resume, data reuse, official alternate audio URL, validation and storage-efficient PCM reuse. Preserved the required 60-meeting AMI split and the original model/training design.
- Added sparse-speech VAD handling, input checks, robust embedding-cache recovery, GPU selection for speaker inference, safe metric handling and Gradio dependency/launcher support.

## Verified here
See `artifacts/software_test_results.txt` for actual execution evidence. All 75 tests passed. Some tests use explicitly labelled model doubles. The Gradio server actually started and answered HTTP requests; Streamlit could not be installed here. The notebook was structurally validated and all embedded source files were materialized and compared against the source tree.

## Outstanding experimental acceptance criteria
This environment has no CUDA and no downloaded AMI corpus or Whisper checkpoints. The package index did not supply required model dependencies. A real Kaggle Run All must still finish training, validation, held-out WER and speaker evaluation before the project can claim full experimental completion. No quota avoidance, zero-error guarantee, or fabricated metrics are claimed. First startup requires internet and supported Python; Windows GPU startup additionally requires a compatible NVIDIA driver. The original project’s team names/IDs and consenting participant demo remain to be supplied by the team.
