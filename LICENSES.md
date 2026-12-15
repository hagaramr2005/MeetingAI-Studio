# Sources and third-party attribution

- AMI Meeting Corpus, AMI Consortium, CC BY 4.0 for released audio/transcription and manual annotations. Official source: https://groups.inf.ed.ac.uk/ami/download/ . Cite Carletta et al. (2005), *The AMI Meeting Corpus: A Pre-Announcement*, MLMI. Use official mixed-headset signals and manual annotations v1.6.2 only. https://creativecommons.org/licenses/by/4.0/
- OpenAI Whisper Small.en: https://huggingface.co/openai/whisper-small.en . See model card and license; Whisper upstream code/weights are MIT licensed. Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*.
- SpeechBrain ECAPA-TDNN: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb (see model card, Apache 2.0). Desplanques et al., *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification*.
- Transformers Whisper API reference: https://huggingface.co/docs/transformers/v4.48.2/en/model_doc/whisper . NXT schema example consulted: https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all (optional fallback mirror when the official audio server fails; any files obtained there are logged with revision and SHA-256; official byte-for-byte match not established).
- Python libraries are installed separately and remain subject to their respective licenses. This package does not include pretrained weights or raw AMI recordings.

- Optional multilingual Whisper Base: https://huggingface.co/openai/whisper-base (MIT); weights downloaded only on demand.
