# CVScope AI

**CVScope AI** is an end-to-end machine learning and NLP system for automated resume classification, unsupervised semantic career clustering, calibrated job-description compatibility scoring, and hybrid Top-K candidate ranking.

The pipeline consolidates 52 raw sub-labels into **11 semantically distinct job families**, enforces six-layer data hygiene (including `cleanlab` label-noise auditing and zero residual HTML artifacts), benchmarks 16 supervised model-feature combinations, discovers latent career clusters with `MiniLM + UMAP (15D)`, and delivers an interactive desktop GUI for live inference and candidate retrieval.

---

## Key Results

| Metric | Result | Configuration |
| :--- | :---: | :--- |
| **Test Top-1 Accuracy** | **91.29%** | `LightGBM` (`TF-IDF + MiniLM`) |
| **Test Balanced Accuracy** | **92.35%** | `LightGBM` (`TF-IDF + MiniLM`) |
| **Test Macro F1** | **0.9141** | `LightGBM` (`TF-IDF + MiniLM`) |
| **Test Top-3 / Top-5 Accuracy** | **99.68% / 99.68%** | `LightGBM` (`TF-IDF + MiniLM`) |
| **Best Clustering (ARI / NMI)** | **0.4268 / 0.5332** | `CAH (Ward)` on `MiniLM + UMAP (15D)` |
| **Peak Silhouette Score** | **0.5984 (k = 11)** | `K-Means` on `MiniLM + UMAP (15D)` |
| **Compatibility Regression (R²)** | **0.9323** | `Ridge (alpha=1.0)` (`MAE=4.00`, `RMSE=5.01`) |
| **Hybrid Ranking (P@5 / MRR@5 / NDCG@5)** | **0.9818 / 1.0000 / 0.9867** | `0.40 LightGBM + 0.60 Ridge` |

---

## Pipeline Architecture

1. **Data Ingestion & Inspection (`1_download_data.py`, `2_explore_data.py`, `3_inspect_categories.py`)**
   - Downloads `InferencePrince555/Resume-Dataset` from Hugging Face (**32,481 raw resumes**, 52 sub-labels) as Parquet and parses normalized role titles from instruction prompts.
2. **Six-Layer Preprocessing & Stratified Splitting (`4_preprocess_and_split.py`, `utils.py`)**
   - Consolidates overlapping technical roles (including `Information Technology`) into a unified `IT & Tech` family and merges closely related non-technical domains into **11 job families**.
   - Removes PII (emails, phone numbers, URLs, demographic markers) and strips HTML artifacts (`l...span` residual rate: **0.00%** across all splits).
   - Removes exact raw duplicates (818), rare classes (`< 30` samples), conflicting/duplicate cleaned texts (774), and short resumes (`< 30` words; 103).
   - Runs `cleanlab` (`5-fold CV`) prior to splitting to remove **572 mislabeled resumes (1.87%)**, eliminating noisy classes (`Agriculture` and `Automobile`).
   - Applies a uniform random cap of **300 resumes per class**, resulting in **2,064 clean, balanced resumes** split strictly **70% / 15% / 15%** (`Train: 1,444 | Val: 310 | Test: 310`).
3. **Feature Engineering (`5_feature_engineering.py`)**
   - Fits all vectorizers and scalers **strictly on Train** to prevent leakage:
     - Bag of Words (`10,000` features)
     - TF-IDF 1–2 grams (`8,000` features, `sublinear_tf=True`)
     - Chunked dense embeddings via `all-MiniLM-L6-v2` (384D, GPU-accelerated)
     - Train-only category centroids and top-30 reference unigram keywords per class
   - Numeric features (`resume_length`, `tech_skill_density`, `years_experience`, `job_desc_similarity`) are used **exclusively** for regression and ranking, never as classifier inputs.
4. **Supervised Classification (`6_train_classifiers.py`)**
   - Benchmarks 16 experiments across `SVM (LinearSVC Calibrated)`, `Logistic Regression`, `Random Forest`, and regularized `LightGBM` on BoW, TF-IDF, Dense Embeddings, and `TF-IDF + Dense Embeddings`.
5. **Unsupervised Clustering, Calibration Regression & Baseline Ranking (`7_clustering_regression_ranking.py`)**
   - Compares `K-Means`, `CAH (Ward)`, and `GMM` across `TF-IDF + SVD (100D)`, `MiniLM (384D, L2)`, and `MiniLM + UMAP (15D)`, with an Elbow/Silhouette sweep (`k = 5..16`).
   - Calibrates composite similarity using Train-only references:
     ```text
     hybrid_similarity = 0.70 × KW_Coverage + 0.20 × Emb_Cosine + 0.10 × TFIDF_Cosine
     ```
   - Evaluates `Linear`, `Ridge`, and `Lasso` compatibility regressors and establishes a TF-IDF baseline ranker.
6. **Hybrid Top-K Candidate Ranking (`8_improved_ranking.py`)**
   - Ranks unseen test-pool candidates using:
     ```text
     Hybrid Score = 0.40 × P_LightGBM(target_cat) + 0.60 × (Ridge_Score / 100.0)
     ```
7. **Desktop GUI Application (`app_gui.py`)**
   - CustomTkinter interface supporting PDF/TXT resume upload, optional custom job descriptions, single-resume classification & keyword overlap breakdown, Top-5 candidate retrieval, and live evaluation metrics.

---

## Project Structure

```text
CVScope-AI/
├── 1_download_data.py
├── 2_explore_data.py
├── 3_inspect_categories.py
├── 4_preprocess_and_split.py
├── 5_feature_engineering.py
├── 6_train_classifiers.py
├── 7_clustering_regression_ranking.py
├── 8_improved_ranking.py
├── app_gui.py
├── audit_v10.py
├── utils.py
├── setup.bat
├── install_ui.bat
├── run1-6.bat
├── run7-8_audit.bat
├── run_app.bat
├── features/                  # Generated feature matrices, vectorizers, centroids & keywords
├── models/                    # Saved classifier, label encoder, regressor & calibration JSON
└── results/                   # Evaluation CSVs, confusion matrix & UMAP clustering plots
```

---

## Installation & Quick Start (Windows)

**Prerequisites:** Python 3.12 (recommended) and an optional NVIDIA GPU with CUDA support for faster embedding extraction.

Run the provided batch scripts **in order**:

1. **Create the virtual environment and install core ML/NLP dependencies**
   ```bat
   setup.bat
   ```
   Creates `venv`, installs required libraries (including `datasets`, `scikit-learn`, `lightgbm`, `cleanlab`, `sentence-transformers`, `umap-learn`, and PyTorch with CUDA 11.8), downloads NLTK/spaCy language resources, and verifies CUDA availability.

2. **Install desktop UI libraries**
   ```bat
   install_ui.bat
   ```
   Installs `customtkinter` and `pypdf`.

3. **Run data ingestion, preprocessing, feature engineering & classification (Stages 1–6)**
   ```bat
   run1-6.bat
   ```

4. **Run clustering, regression & hybrid Top-5 ranking (Stages 7–8)**
   ```bat
   run7-8_audit.bat
   ```

5. **Launch the interactive desktop application**
   ```bat
   run_app.bat
   ```

---

## Detailed Benchmarks

### 1. Classification Generalization (`LightGBM [TF-IDF + MiniLM]`)

| Split | Top-1 Acc | Balanced Acc | Top-3 Acc | Top-5 Acc | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (1,444)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Validation (310)** | 0.9097 | 0.9172 | 0.9935 | 1.0000 | 0.9071 | 0.9087 |
| **Test (310)** | **0.9129** | **0.9235** | **0.9968** | **0.9968** | **0.9141** | **0.9117** |

### 2. Unsupervised Semantic Clustering

| Representation Space | Algorithm | Silhouette | Davies-Bouldin | ARI | NMI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `TF-IDF + SVD (100D)` | K-Means | 0.1004 | 2.7534 | 0.3103 | 0.5106 |
| `TF-IDF + SVD (100D)` | CAH (Ward) | 0.0878 | 2.9420 | 0.2419 | 0.4815 |
| `TF-IDF + SVD (100D)` | GMM | 0.0991 | 2.6320 | 0.2609 | 0.4986 |
| `MiniLM Emb (384D, L2)` | K-Means | 0.0962 | 2.4877 | 0.3679 | 0.5027 |
| `MiniLM Emb (384D, L2)` | CAH (Ward) | 0.0718 | 2.6060 | 0.2806 | 0.4732 |
| **`MiniLM + UMAP (15D)`** | **K-Means** | **0.5984** | **0.5780** | 0.4259 | 0.5282 |
| **`MiniLM + UMAP (15D)`** | **CAH (Ward)** | 0.5834 | 0.6632 | **0.4268** | **0.5332** |
| `MiniLM + UMAP (15D)` | GMM | 0.5702 | 0.5781 | 0.3702 | 0.5255 |

*Note: Silhouette and Davies-Bouldin are computed inside the reduced UMAP 15D manifold; external metrics (`ARI`, `NMI`) independently validate cluster alignment with the 11 true job families.*

### 3. Compatibility Regression (Test Set)

| Model | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| Multiple Linear Regression | 4.0010 | **5.0067** | **0.9323** |
| **Ridge Regression (`alpha=1.0`)** | 4.0006 | 5.0068 | **0.9323** |
| Lasso Regression (`alpha=0.1`) | **3.9987** | 5.0198 | 0.9319 |

*Methodological note: Because the dataset does not include human recruiter scores, the Ridge model acts as a calibrated approximation model consolidating similarity, skill density, and experience into a unified 0–100 score for ranking.*

### 4. Top-5 Candidate Retrieval (Test Pool)

| System | Precision@5 | Recall@5 | MRR@5 | NDCG@5 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`TF-IDF + Skill Density`) | 0.8727 | 0.1874 | 0.9545 | 0.8804 |
| **Hybrid (`0.40 LightGBM + 0.60 Ridge`)** | **0.9818** | **0.2160** | **1.0000** | **0.9867** |

---

## Visual Outputs

After running Stages 6 and 7, key evaluation plots are saved to `results/`:

![Confusion Matrix](results/confusion_matrix.png)
![Elbow and Silhouette](results/v10_clustering_elbow_silhouette.png)
![UMAP 2D Clusters](results/v10_clustering_umap2d.png)

---

## Tech Stack

- **Core ML & NLP:** `scikit-learn`, `lightgbm`, `sentence-transformers` (`all-MiniLM-L6-v2`), `umap-learn`, `cleanlab`, `nltk`, `spacy`, `torch` (CUDA 11.8)
- **Data & Storage:** `datasets`, `pandas`, `pyarrow`, `numpy`, `scipy`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **Desktop GUI:** `customtkinter`, `pypdf`

---

## License

This project is released for portfolio, research, and educational demonstration purposes. The source dataset is hosted at [`InferencePrince555/Resume-Dataset`](https://huggingface.co/datasets/InferencePrince555/Resume-Dataset) on Hugging Face.
