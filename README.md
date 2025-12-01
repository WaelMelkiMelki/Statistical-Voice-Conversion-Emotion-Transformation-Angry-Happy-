# 🎭 Statistical Voice Conversion: Emotion Transformation (Angry → Happy)

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-success.svg)]()

This repository implements a **statistical Voice Conversion (VC)** system for transforming emotional speech content using **Gaussian Mixture Models (GMM)** and the **WORLD Vocoder**. The system converts *Angry* speech to *Happy* speech while preserving linguistic content and speaker identity.

---

## 🧠 Theoretical Foundation

The conversion pipeline is grounded in the **source-filter theory** of speech production and probabilistic statistical mapping.

### 1. Speech Decomposition (WORLD Vocoder)

Speech is parameterized into three independent components:

- **F0 (Fundamental Frequency)**: Controls pitch and prosody (the *excitation source*)
- **SP (Spectral Envelope)**: Encodes timbre and vocal tract resonances (the *filter*)
- **AP (Aperiodicity)**: Represents breathiness and noise characteristics

The synthesis model follows the convolution principle:

```
S(t) = [Source(F0, AP) ⊗ Filter(SP)](t)
```

To enable efficient statistical modeling, the high-dimensional spectral envelope SP is compressed into **Mel-Cepstral Coefficients (MCEP)** via Discrete Cosine Transform (DCT), reducing dimensionality from 513 to 24 coefficients.

---

### 2. Temporal Alignment (Dynamic Time Warping)

Emotional speech exhibits temporal variability—the same utterance spoken with different emotions has varying durations. **Dynamic Time Warping (DTW)** finds the optimal frame-to-frame alignment between source and target sequences by minimizing cumulative distance:

```
γ(i,j) = d(xᵢ, yⱼ) + min { γ(i-1,j), γ(i,j-1), γ(i-1,j-1) }
```

Where:
- `d(xᵢ, yⱼ)` is the Euclidean distance between frames
- `γ(i,j)` accumulates the total alignment cost

This produces temporally synchronized feature pairs for training.

---

### 3. Statistical Modeling (Gaussian Mixture Model)

We model the joint probability distribution of aligned source **X** and target **Y** features using a GMM with *K* mixture components:

```
P(Z) = Σₖ wₖ 𝒩(Z | μₖ, Σₖ)     where Z = [X]
                                           [Y]
```

The covariance matrix captures cross-correlations between spaces:

```
Σₖ = [ Σₖˣˣ   Σₖˣʸ ]
     [ Σₖʸˣ   Σₖʸʸ ]
```

Training uses the **Expectation-Maximization (EM)** algorithm to estimate:
- Mixture weights `wₖ`
- Component means `μₖ = [μₖˣ, μₖʸ]ᵀ`
- Covariance matrices `Σₖ`

---

### 4. Conversion Function (MMSE Regression)

For a new source feature vector **x**, the converted target **ŷ** is estimated via **Minimum Mean Square Error (MMSE)** regression:

```
ŷ = Σₖ P(k|x) · [ μₖʸ + Σₖʸˣ (Σₖˣˣ)⁻¹ (x - μₖˣ) ]
```

**Breaking it down:**

1. **P(k|x)**: Posterior probability (responsibility) of component *k* given input **x**
   ```
   P(k|x) = wₖ 𝒩(x | μₖˣ, Σₖˣˣ) / Σⱼ wⱼ 𝒩(x | μⱼˣ, Σⱼˣˣ)
   ```

2. **Σₖʸˣ (Σₖˣˣ)⁻¹**: Linear transformation matrix (the "rotation" from source to target space)

3. **(x - μₖˣ)**: Distance from the source cluster center

This produces a **weighted combination of local linear mappings**, where each GMM component contributes proportionally to how well it explains the input.

---

## 🛠️ System Architecture

```mermaid
graph LR
    A[Source WAV Angry] --> B[Feature Extraction WORLD]
    C[Target WAV Happy] --> B
    B --> D[DTW Alignment]
    D --> E[GMM Training EM Algorithm]
    E --> F[Trained Models pkl]
    
    G[New Source WAV] --> H[Analysis F0 MCEP AP]
    H --> I[Statistical Mapping via GMM]
    F -.-> I
    I --> J[WORLD Synthesis]
    J --> K[Converted WAV Happy]
    
    style F fill:#e8f5e9,stroke:#2e7d32
    style K fill:#fce4ec,stroke:#880e4f
```

---

## 📂 Project Structure

```
📁 Voice-Conversion/
├── 0_Analyse_Synthèse.py          # Verification: WORLD analysis-synthesis sanity check
├── 1_features_extract.py          # Extract F0, MCEP (Static+Δ+ΔΔ), AP → .npz
├── 2_train_gmm_MCEP_only_DTW.py   # Train GMM for timbre (144D MCEP with DTW)
├── 3_train_gmm_f0_only.py         # Train GMM for prosody (2D log-F0)
├── 5_convert_all.py               # Full conversion pipeline (load models → convert → synthesize)
│
├── cache_feats/                   # Extracted features (.npz)
├── conversion_complete_results/   # Output converted audio
└── Dataset/
    └── Emotion/
        ├── Angry/                 # Source emotion .wav files
        └── Happy/                 # Target emotion .wav files
```

---

## 🚀 Quick Start Guide

### Prerequisites

Install dependencies:

```bash
pip install numpy scipy librosa pyworld scikit-learn joblib matplotlib dtw-python
```

**Requirements:**
- Python 3.8+
- WORLD Vocoder (via `pyworld`)
- 16 kHz mono audio files

---

### Setup

1. **Organize your dataset:**

```
Dataset/
└── Emotion/
    ├── Angry/
    │   ├── 03a01Wa.wav
    │   ├── 03a02Wb.wav
    │   └── ...
    └── Happy/
        ├── 03a01Fa.wav
        ├── 03a02Fb.wav
        └── ...
```

2. **Update configuration** in each script:
```python
BASE_DATA_DIR = r"C:\Your\Path\To\Dataset\Emotion"
SOURCE_EMOTION = 'Angry'
TARGET_EMOTION = 'Happy'
```

---

### Execution Pipeline

#### **Step 1: Feature Extraction**
```bash
python 1_features_extract.py
```
- Extracts F0 (log-scale), MCEP (24D + Δ + ΔΔ = 72D), VUV (voiced/unvoiced), AP
- Outputs: `cache_feats/*.npz`

---

#### **Step 2: Train Statistical Models**

**Train MCEP mapper (timbre/spectral conversion):**
```bash
python 2_train_gmm_MCEP_only_DTW.py
```
- Aligns features using DTW
- Trains 64-component GMM on joint 144D vector [Source_72D, Target_72D]
- Outputs: `gmm_map_Angry_to_Happy_64comp_mcep_144dim.pkl`

**Train F0 mapper (prosody/pitch conversion):**
```bash
python 3_train_gmm_f0_only.py
```
- Trains 64-component GMM on joint 2D vector [Source_logF0, Target_logF0]
- Outputs: `gmm_map_Angry_to_Happy_64comp_logf0_2dim.pkl`

---

#### **Step 3: Voice Conversion**
```bash
python 5_convert_all.py
```
- Loads trained GMMs
- Converts F0 and MCEP using statistical mapping
- Synthesizes converted audio using WORLD vocoder
- Outputs: `conversion_complete_results/audio/*.wav`

---

## 📊 Technical Details

### Feature Dimensions

| Feature | Source | Target | Joint (Training) | Conversion Output |
|---------|--------|--------|------------------|-------------------|
| **F0** | 1D (log) | 1D (log) | 2D | 1D (log) |
| **MCEP** | 72D (24×3) | 72D (24×3) | 144D | 24D (static only) |

**Note:** MCEP training uses full 72D (static + Δ + ΔΔ) for better temporal modeling, but conversion outputs only 24D static coefficients for synthesis.

### Hyperparameters

```python
SR = 16000                # Sample rate
FRAME_PERIOD = 5.0        # Frame shift (ms)
MCEP_DIM = 24             # Mel-cepstral order
FFT_SIZE = 1024           # FFT length
GMM_COMPONENTS = 64       # Mixture components
```

---

## 📈 Results & Analysis

### ✅ Strengths
- **Prosody transformation**: Successfully shifts pitch contour and variance (F0 mean/std)
- **Timbre conversion**: Modifies vocal tract characteristics (formant positions)
- **Speaker preservation**: Maintains speaker identity through AP retention

### ⚠️ Limitations

1. **Oversmoothing**: GMM averaging reduces spectral detail → slightly muffled output
2. **AP copying**: Aperiodicity inherited from source may introduce metallic artifacts
3. **Data dependency**: Quality heavily depends on parallel data alignment (DTW accuracy)
4. **Computational cost**: Frame-by-frame GMM inference is slow for long audio

### Potential Improvements
- Add **Global Variance (GV) correction** to restore spectral dynamics
- Train **AP conversion model** instead of copying
- Use **DNN-based mappings** (e.g., WaveNet, Transformer) for higher fidelity
- Implement **real-time streaming** conversion

---

## 🔬 Mathematical Derivation (Detailed)

### MMSE Conversion Derivation

Given the joint Gaussian distribution for component *k*:

```
[X]  ~  𝒩 ([ μₖˣ ],  [ Σₖˣˣ   Σₖˣʸ ])
[Y]         [ μₖʸ ]   [ Σₖʸˣ   Σₖʸʸ ]
```

The conditional distribution **Y|X=x** is Gaussian:

```
P(Y|X=x, k) = 𝒩(Y | μₖʸ|ₓ, Σₖʸ|ₓ)
```

Where the conditional mean is:

```
μₖʸ|ₓ = μₖʸ + Σₖʸˣ (Σₖˣˣ)⁻¹ (x - μₖˣ)
```

The MMSE estimate marginalizes over all components:

```
E[Y|X=x] = Σₖ P(k|x) · μₖʸ|ₓ
```

This is the formula implemented in `convert_mcep_with_gmm_full()` and `convert_f0_with_gmm()`.

---

## 🎯 Example Output

**Input:** Angry speech (high pitch, tense voice)  
**Output:** Happy speech (elevated pitch with positive intonation, relaxed timbre)

```
Original: 03a01Wa.wav (Angry) → Converted: 03a01Wa_converted.wav (Happy)
```

Listen to samples in `conversion_complete_results/audio/`

---

## 📚 References

1. Toda, T., et al. (2007). "Voice Conversion Based on Maximum Likelihood Estimation of Spectral Parameter Trajectory." *IEEE TASLP*.
2. Morise, M., et al. (2016). "WORLD: A Vocoder-Based High-Quality Speech Synthesis System." *IEICE Transactions*.
3. Stylianou, Y., et al. (1998). "Continuous Probabilistic Transform for Voice Conversion." *IEEE TSP*.

---

## 👤 Author

**Wael Melki**  
*Signal Processing & AI Workshop*

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/wael-melki-097b56202/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=for-the-badge&logo=github)](https://github.com/waelmelki)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- WORLD Vocoder by Morise Lab
- scikit-learn for GMM implementation
- DTW-Python library for alignment

---

**⭐ If you find this project useful, please give it a star!**