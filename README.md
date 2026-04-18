# 😏 Sarcasm Detection Intelligence

A professional deep learning pipeline built to detect linguistic irony and sarcasm in news headlines utilizing the DistilBERT transformer architecture, featuring advanced analytics and optimization.

## 🎯 Key Features
- **Linguistic EDA**: Detailed visual analysis of headline distributions and vocabulary heatmaps (WordClouds).
- **Contextual Augmentation**: Advanced synonym replacement via `nlpaug` and WordNet to enhance model resilience.
- **Bayesian Optimization**: Automated hyperparameter tuning powered by **Optuna** for peak performance.
- **Transformer-based Inference**: Powered by `distilbert-base-uncased` for high-accuracy text classification.
- **Interactive Dashboard**: Streamlit interface for real-time ironical pattern analysis.

## 🏗️ Project Architecture
```
sarcasm_detection/
├── 📂 app/              # Streamlit inference dashboard
├── 📂 src/core/         # Library logic (config, dataset, model)
├── 📂 scripts/          # Automation (EDA, Augment, Tune, Train)
├── 📂 data/             # Dataset storage & augmented artifacts
├── 📂 models/           # Trained model checkpoints
├── 📂 outputs/          # Visualizations & Statistical reports
├── 📄 pyproject.toml    # Metadata & Dependency management
├── 📄 Makefile          # Task shortcuts
└── 📄 README.md         # Documentation
```

## 🚀 Professional Workflow

### 1. Installation & Data Setup
```bash
make install
make setup
```

### 2. Exploratory Data Analysis
Analyze class distribution, headline lengths, and common satirical keywords:
```bash
make eda
```

### 3. Data Augmentation
Generate contextual synonyms to boost training data robustness:
```bash
make augment
```

### 4. Hyperparameter Tuning
Automate the search for the best learning rates and batch sizes:
```bash
make tune
```

### 5. Training & Deployment
```bash
make train
make dashboard
```

## 👤 Author
**Sukhendu Biswas**  
AI/ML Engineer
