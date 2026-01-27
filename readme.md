```markdown
# Advanced Multimodal Deception Detection

A real-time AI system for detecting deceptive behavior using **text, audio, and visual cues**, based on a **peer-reviewed IEEE conference publication**.

---

## Overview

Human deception detection is unreliable and often no better than chance. Traditional methods such as intuition or polygraphs suffer from bias and low accuracy.  
This project presents a **real-time multimodal deception detection system** that integrates **NLP, speech analysis, and computer vision** to identify deceptive behavior with higher reliability.

The system uses **early multimodal fusion**, enabling synchronized inference across modalities and outperforming traditional late-fusion techniques.

---

## Key Contributions

- Real-time multimodal deception detection pipeline
- Early fusion of text, audio, and visual embeddings
- Low-latency inference suitable for live scenarios
- Evaluated on **Dolos** and **PolitiFact** datasets
- Published and indexed on **IEEE Xplore**

---

## System Architecture

```

Input (Video / Audio / Text)
│
├── Text Module (TF-IDF + BiLSTM)
├── Audio Module (TensorFlow-based vocal model)
└── Visual Module (OpenCV + CNN)
│
Early Multimodal Fusion
│
Dynamic Threshold Classifier
│
Real-Time Deception Output

```

---

## Datasets

### Dolos Dataset
- Multimodal video dataset
- Facial expressions, eye movements, vocal cues
- Binary labels: Deceptive / Truthful

### PolitiFact Dataset
- 11,188 labeled textual claims
- Binary labels: True / False
- Used for linguistic deception modeling

---

## Models & Methods

### Text Analysis
- TF-IDF vectorization
- Bidirectional LSTM for contextual understanding

### Audio Analysis
- Vocal feature extraction (pitch, fluency, pauses)
- TensorFlow-based deep learning models

### Visual Analysis
- OpenCV real-time pipelines
- Micro-expression and eye-movement detection

### Fusion Strategy
- **Early multimodal fusion**
- Improved synchronization and accuracy over late fusion

---

## Performance Metrics

Evaluated on Dolos and PolitiFact datasets:

- **Precision:** 85.12%
- **Recall:** 82.12%
- **F1 Score:** 83.98%
- **Latency:** <100 ms (real-time inference)

The model demonstrates stronger detection of deceptive behavior than truthful classification due to contextual limitations, addressed partially via **dynamic decision thresholds**.

---

## Applications

- Law enforcement interrogation support
- Corporate screening & fraud prevention
- Behavioral security systems
- Human resource risk assessment

---

## Ethical Considerations

- Not intended as a standalone truth oracle
- Requires informed consent for real-world use
- Bias mitigation and privacy protection are critical
- Designed as a **decision-support system**, not a final authority

---

## Publication

**Advance Deception Detection using Multi-Modal Analysis**  
Krisha Patel, Priyanshi Airen, **Swayam Singh**

Published in:  
**2025 2nd International Conference on Research Methodologies in Knowledge Management,  
Artificial Intelligence and Telecommunication Engineering (RMKMATE)**

- Publisher: IEEE  
- Conference Location: Chennai, India  
- Conference Date: 07–08 May 2025  
- DOI: **10.1109/RMKMATE64874.2025.11042349**  
- IEEE Xplore: https://ieeexplore.ieee.org/document/11042349  

---

## Tech Stack

- Python
- PyTorch
- TensorFlow
- OpenCV
- PyAudio
- NumPy / Pandas
- Scikit-learn

---

## Future Work

- Transformer-based text encoders
- Improved contextual reasoning
- Edge-device optimization
- Fairness and bias auditing

---

## Author

**Swayam Singh**  
AI · Data · Security Engineering
```

---

