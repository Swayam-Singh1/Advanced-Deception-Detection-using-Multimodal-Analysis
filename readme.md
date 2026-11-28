# Advanced Deception Detection using Multimodal Analysis (DDUMA)

**Current implementation:** [`redesign/`](./redesign/) — Real-life Trial aligned samples, three modality scorers, logistic stacking fusion, Uncertain abstention.

**Legacy mini-project** (PolitiFact×Dolos-era code, papers, old Keras weights): [`legacy/`](./legacy/).

## Redesign in one paragraph

We score **the same courtroom clip** three ways (transcript text, audio speech features, MediaPipe visual behavior), then fuse the probabilities with **logistic stacking**. PolitiFact claim-veracity rows are **not** fused with behavior. DOLOS media is abandoned for this phase. Metrics come only from `redesign/scripts/eval.py`.

See [`redesign/README.md`](./redesign/README.md) for setup, pipeline commands, and honest limitations.

```bash
pip install -r redesign/requirements.txt
# place Real-life Trial under data/real-life-trial/ (see redesign README)
python redesign/scripts/run_pipeline.py
python redesign/runtime/demo.py --seconds 6
```
