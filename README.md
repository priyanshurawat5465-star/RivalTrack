# RivalTrack — E-Commerce Competitor Sentiment & Defect Intelligence

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://rivaltrack.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Stacking_Ensemble-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Gradient_Boosting-2E8B57?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![spaCy](https://img.shields.io/badge/spaCy-Dependency_Parsing-09A3D5?style=for-the-badge&logo=spacy&logoColor=white)](https://spacy.io/)

**RivalTrack** is an end-to-end Machine Learning and Aspect-Based Sentiment Analysis (ABSA) platform that transforms unstructured e-commerce product reviews into component-level defect diagnostics, 80/20 Pareto failure charts, and side-by-side competitor quality benchmarks.

### **[Try the Live Application &rarr; https://rivaltrack.streamlit.app/](https://rivaltrack.streamlit.app/)**

---

## Why RivalTrack?

Standard sentiment classifiers fail on real e-commerce reviews because customers frequently praise one feature while reporting a failure in another—for example: *"The display is gorgeous, **but** the battery drains super fast and the mic is garbage."* A document-level model assigns a single blurred polarity and misses which exact component is failing.

RivalTrack solves this by combining:
1. **Contrastive Clause-Level ABSA** — Splits compound reviews across discourse pivots (`"but"`, `"however"`, `"although"`), evaluates a **3-token syntactic negation window**, and isolates failing components strictly from negative clauses using **spaCy (`en_core_web_sm`)** dependency parsing.
2. **2-Tier Out-of-Fold Stacking Ensemble** — Fuses **Calibrated `LinearSVC`** (high precision), **`MultinomialNB`** (word-frequency likelihood), and **`LightGBM`** (non-linear recall) through a leak-free **5-Fold Stratified OOF** pipeline into a **`LogisticRegression` meta-learner**.
3. **Real-Time Competitor Benchmarking** — Scrapes live multi-page product reviews directly from e-commerce URLs, computes product defect rates, identifies the vital 20% of components driving 80% of complaints, and exports audited CSV defect reports.

---

## Application Showcase

### 1. Clause-Level ABSA Inspector
Decomposes mixed reviews clause-by-clause, normalizes slang/typos (e.g., `"btry"` &rarr; `"battery"`), scores compositional polarity alongside stacking ML probabilities, and isolates only the failing product components.

![Clause-Level ABSA Inspector](assets/screenshots/ClauseInspector.png)

### 2. Live Product URL Intelligence & 80/20 Defect Pareto
Extracts multi-page reviews from live product URLs, classifies every review in real time, renders an interactive dual-axis **80/20 Pareto Chart** highlighting primary failure drivers, and exports an audited CSV log.

![Live Product Defect Analysis](assets/screenshots/ProductDefectAnalysis.png)

### 3. Head-to-Head Competitor Benchmarking
Ingests two competing product URLs simultaneously to compute reliability deltas, declare an automated benchmark winner, and compare component-level failure counts side by side.

![Head-to-Head Competitor Analysis](assets/screenshots/HeadToHead_Competitor_analysis.png)

### 4. Historical Category Pareto Analytics
Aggregates defect distributions across the verified historical corpus (**Footwear, Electronics, Appliances, Apparel**) to expose recurring domain-level quality bottlenecks.

![Historical Category Pareto Analytics](assets/screenshots/HistoricalAnalyticsOfDataset.png)

### 5. Responsive Dark/Light UI & Mobile Experience
Built with a custom theme engine (Dark & Light high-contrast modes), atomic `st.form` state handling, and responsive mobile layouts with auto-collapsing navigation and touch-optimized charts.

<p align="center">
  <img src="assets/screenshots/MobileView.jpeg" alt="RivalTrack Mobile View" width="320" />
</p>

---

## System Architecture

```mermaid
flowchart TD
    A["Custom Playwright Spider<br/>16,593 Raw Flipkart Reviews"] --> B["NLP Cleaning & Deduplication<br/>13,860 Verified Reviews"]
    B --> C["TF-IDF Vectorizer<br/>5,999 Synchronized Features"]
    C --> D1["Calibrated LinearSVC<br/>High Defect Precision"]
    C --> D2["MultinomialNB<br/>Fast Word-Frequency Likelihood"]
    C --> D3["LightGBM<br/>High Defect Recall"]
    D1 --> E["5-Fold Stratified OOF Matrix<br/>Zero Data Leakage"]
    D2 --> E
    D3 --> E
    E --> F["Layer-2 Meta-Learner<br/>Logistic Regression"]

    G["Live Review / Product URL"] --> H["Contrastive Clause Splitter<br/>+ 3-Token Negation Window"]
    H --> I["spaCy en_core_web_sm<br/>POS & Dependency Parsing"]
    F --> J["Hybrid ABSA Engine"]
    I --> J
    J --> K["Streamlit Executive Dashboard<br/>KPIs, 80/20 Pareto & Head-to-Head"]
```

---

## Dataset & Model Performance

### Corpus Engineering
* **Raw Harvest (`src/spider.py`):** 16,593 authentic e-commerce reviews scraped across **4 product domains** (Footwear, Electronics, Appliances, Apparel) with automated bandwidth conservation and text-hash deduplication.
* **Verified Training Corpus (`data/cleaned_absa_corpus.csv`):** **13,860** cleaned, length-validated reviews labeled as binary defect targets (`rating <= 3.0` &rarr; `0: Defect`, `rating > 3.0` &rarr; `1: Positive`), maintaining a realistic **27.8% Defect / 72.2% Positive** class distribution.
* **Leak-Free Validation Strategy:**
  1. **Stratified 80/20 Holdout Split:** 11,088 training samples / 2,772 locked unseen holdout test samples.
  2. **5-Fold Stratified OOF Cross-Validation:** Preserves exact class balance across every fold so Layer-2 trains strictly on out-of-sample probabilities.
  3. **Internal 3-Fold Platt Calibration (`CalibratedClassifierCV`):** Converts `LinearSVC` hyperplane margins into calibrated `[0, 1]` probabilities.

### Layer-1 Base Learners (5-Fold Stratified OOF — 11,088 Reviews)

| Layer-1 Model | OOF Accuracy | Defect Precision | Defect Recall | Defect F1 | ROC-AUC | Role in Ensemble |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Calibrated `LinearSVC`** | 78.11% | **72.43%** | 34.48% | 0.4672 | 0.7759 | Minimizes false defect alarms |
| **`MultinomialNB`** | **78.24%** | 68.46% | 40.44% | 0.5085 | 0.7592 | Stable word-frequency baseline |
| **`LightGBM`** | 75.75% | 55.33% | **66.82%** | **0.6053** | **0.8039** | Captures complex defect patterns |

### Layer-2 Stacking Meta-Learner (Unseen Holdout Set — 2,772 Reviews)

| Metric | Score | Breakdown on Unseen Holdout |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.8087** | Outperforms every individual Layer-1 model |
| **Defect F1-Score** | **0.6094** | Balanced defect detection on imbalanced reviews |
| **Defect Recall** | **67.57%** | 521 of 771 actual defects caught |
| **Defect Precision** | **55.48%** | 521 true defects out of 939 flagged alerts |
| **Overall Accuracy** | **75.90%** | 2,104 / 2,772 reviews classified correctly |

---

## Tech Stack

* **Machine Learning & NLP:** Python 3.11, Scikit-Learn (`LinearSVC`, `CalibratedClassifierCV`, `MultinomialNB`, `LogisticRegression`, `TfidfVectorizer`), LightGBM, spaCy (`en_core_web_sm`), NLTK
* **Data Scraping & Processing:** Playwright, Requests, Pandas, NumPy, Joblib
* **Frontend & Visualization:** Streamlit, Plotly (dual-axis Pareto & grouped comparison charts), custom responsive CSS (Dark/Light themes)
* **Deployment & Automation:** Streamlit Community Cloud, GitHub Actions Playwright keep-alive workflow (`.github/workflows/keep_alive.yml`)

---

## Project Structure

```text
RivalTrack/
├── .devcontainer/
│   └── devcontainer.json              # Pre-configured development container
├── .github/
│   └── workflows/
│       └── keep_alive.yml             # Scheduled 12h Playwright keep-alive workflow
├── assets/
│   └── screenshots/                   # Dashboard & mobile UI previews
│       ├── ClauseInspector.png
│       ├── HeadToHead_Competitor_analysis.png
│       ├── HistoricalAnalyticsOfDataset.png
│       ├── MobileView.jpeg
│       └── ProductDefectAnalysis.png
├── data/
│   ├── raw_scraped_corpus.csv         # 16,593 raw harvested reviews
│   └── cleaned_absa_corpus.csv        # 13,860 deduplicated, labeled reviews
├── models/
│   ├── tfidf_vectorizer.pkl           # Synchronized 5,999-feature TF-IDF vectorizer
│   ├── layer1_base_models.pkl         # Fitted LinearSVC, MultinomialNB, LightGBM
│   ├── layer2_meta_model.pkl          # Fitted Logistic Regression meta-learner
│   ├── oof_layer1_data.pkl            # 5-Fold OOF probability matrices & benchmarks
│   ├── linearsvc_model.pkl            # Standalone calibrated baseline model
│   ├── model.pkl                      # Legacy baseline artifact
│   └── vectorizer.pkl                 # Legacy baseline vectorizer
├── src/
│   ├── spider.py                      # Async Playwright multi-category review scraper
│   ├── live_scraper.py                # On-demand URL scraper for Streamlit inference
│   ├── clean_data.py                  # Corpus cleaning, filtering, and binary labeling
│   ├── nlp_pipeline.py                # Text normalization, negation handling, TF-IDF
│   ├── eda_aspects.py                 # Exploratory aspect distribution analysis
│   ├── train_baseline.py              # Baseline LinearSVC benchmark script
│   ├── train_layer1_oof.py            # 5-Fold Stratified OOF Layer-1 trainer
│   ├── train_layer_2_meta.py          # Layer-2 Logistic Regression meta-learner trainer
│   └── absa_engine.py                 # Hybrid clause-level ABSA & stacking inference engine
├── app.py                             # 5-module interactive Streamlit web application
├── requirements.txt                   # Pinned production dependencies
├── .gitignore
└── README.md
```

---

## Local Setup & Running the App

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/priyanshurawat5465-star/RivalTrack.git](https://github.com/priyanshurawat5465-star/RivalTrack.git)
cd RivalTrack
pip install -r requirements.txt
```

### 2. Launch the Dashboard
```bash
streamlit run app.py
```

### 3. (Optional) Retrain the 2-Tier Stacking Ensemble
To regenerate the TF-IDF vectorizer, 5-Fold OOF matrices, and Layer-1/Layer-2 models from scratch:
```bash
python src/train_layer1_oof.py
python src/train_layer_2_meta.py
```
> **Note:** Always run `train_layer1_oof.py` followed by `train_layer_2_meta.py` together so the feature dimension of `models/tfidf_vectorizer.pkl` stays synchronized with all base classifiers.

---

## Data Privacy & Compliance

* **Zero PII Collection:** Only publicly visible e-commerce product reviews and star ratings are analyzed; reviewer names, account IDs, and personal identifiers are discarded during ingestion.
* **DPDP Act, 2023 Alignment:** Designed strictly for non-commercial analytics, portfolio demonstration, and aggregate product quality benchmarking using publicly available data.

---

<p align="center">
  <strong>Built by Priyanshu Rawat</strong> &bull; <a href="https://rivaltrack.streamlit.app/">Launch RivalTrack Live</a>
</p>