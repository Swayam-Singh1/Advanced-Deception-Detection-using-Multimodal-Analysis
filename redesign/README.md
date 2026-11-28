# DDUMA Redesign — score-then-fuse

Aligned-sample multimodal deception detection on **Real-life Trial** (Pérez-Rosas / Mihalcea ICMI 2015).

One clip → `p_text`, `p_speech`, `p_vision` → **logistic stacking** → Truth / Lie / **Uncertain**.

## What changed vs legacy

| Legacy (`legacy/`) | Redesign |
|--------------------|----------|
| PolitiFact text × Dolos behavior stitching | Dropped — invalid pairing |
| DOLOS media / annotation-only fusion | Abandoned for media |
| Hardcoded `Gender=1.0` | Omitted |
| Unverifiable 85% / 82% / 84% claims | Metrics only from `eval.py` → `metrics/test_metrics.json` |
| Windows-absolute `Testing.py` | Portable `runtime/demo.py` + queues |

## Architecture

```text
official transcript ──► TF-IDF + calibrated LR ──► p_text ─┐
clip audio ───────────► speech features + MLP/LR ─► p_speech┤─► logistic stacking ─► p_fuse
clip video ───────────► MediaPipe FaceMesh/Hands ► p_vision─┘         │
                                                         Uncertain band (τ_truth, τ_lie)
```

Student-scale models by design (sklearn). The **story** is three modality scorers + late score fusion with train/serve feature parity — not deep CNN theater.

## Data

1. Download [RealLifeDeceptionDetection.2016.zip](https://web.eecs.umich.edu/~mihalcea/downloads/RealLifeDeceptionDetection.2016.zip)
2. Extract to `data/real-life-trial/Real-life_Deception_Detection_2016/`
3. Label coding: truthful=0, deceptive=1
4. Splits: **label-stratified** 70/15/15 (no speaker IDs in release) → frozen `data/splits.json`

## Quickstart

```bash
# from repo root
pip install -r redesign/requirements.txt
python redesign/scripts/run_pipeline.py
# or step-by-step:
python redesign/scripts/prepare_data.py
python redesign/scripts/extract_features.py
python redesign/scripts/train_modality.py
python redesign/scripts/train_fusion.py
python redesign/scripts/eval.py

# headless demo (stub mic/cam; real queues + fusion)
python redesign/runtime/demo.py --seconds 6 --transcript "No sir I did not."
# offline clip scoring
python redesign/runtime/demo.py --clip path/to/clip.mp4 --transcript "..."
```

## Honest limits

- **N=121** clips — weak for strong generalization / fusion claims; report CIs and selective-prediction coverage.
- **No speaker IDs** — same speaker may appear across splits (document as leakage risk).
- Live **ASR** is for demo only; training text uses **official transcripts**.
- Not for employment, interrogation, HR, or forensic decisions.
- Do **not** reuse legacy accuracy numbers; read `redesign/metrics/test_metrics.json`.

## Package layout

```text
redesign/
  config/default.yaml
  features/          # shared train + serve extractors
  scripts/           # prepare_data, extract, train_*, eval, run_pipeline
  runtime/demo.py    # Testing.py replacement
  data/              # canonical_samples, splits, exclusions
  models/            # scorers + fusion artifacts (after train)
  preprocessors/
  metrics/
  Results/
```

Legacy mini-project code lives under `/legacy` (formerly `SEM 6 - MINI`).
