# Experimental Comparison of Classical and Quantum Machine Learning Models

An experimental study comparing classical machine learning, quantum machine learning, and hybrid quantum-classical approaches across multiple datasets and learning tasks.

## 1. Overview

Quantum Machine Learning (QML) combines concepts from quantum computing and machine learning to explore alternative approaches to data representation, feature mapping, and model training.

This project investigates the performance of classical machine learning models against quantum and hybrid quantum-classical models across different datasets.

The primary objective is to evaluate their predictive performance and computational characteristics, identify dataset-dependent differences, and understand the practical limitations of quantum machine learning.

Rather than assuming quantum models are superior, this study focuses on experimental comparison and evidence-based analysis.

## 2. Research Objectives

- Compare classical and quantum machine learning approaches across multiple datasets.
- Evaluate the performance of quantum kernel-based learning.
- Investigate hybrid quantum-classical learning architectures.
- Analyze accuracy and computational requirements.
- Study how dataset characteristics influence model performance.
- Identify the practical limitations of quantum machine learning.

## 3. Datasets

The experiments cover the following datasets and learning problems:

| Dataset | Learning Task |
|---|---|
| Ad Hoc | Classification |
| Bars and Stripes | Pattern classification |
| Bit Parity | Binary classification |
| Iris | Multiclass classification |
| Ising | Classification |
| Two Moons | Nonlinear classification and clustering |
| RadioML 2016.10a | Radio signal modulation classification |

The experiments use different datasets to investigate model behavior across synthetic, structured, nonlinear, and communication-related data.

## 4. Models Evaluated

Across the experiments, four classical and four quantum or hybrid model configurations are investigated. The specific models evaluated may vary depending on the dataset and experiment.

### Classical Models

- Support Vector Machine (SVM)
- Random Forest (RF)
- Extreme Gradient Boosting (XGBoost)
- Light Gradient Boosting Machine (LightGBM)

### Quantum and Hybrid Models

- Quantum Support Vector Classifier (QSVC)
- Quantum Random Forest (QERF)
- Quantum-Enhanced XGBoost (QEXGB)
- Quantum-Enhanced LightGBM (QELGBM)

The quantum-enhanced tree-based approaches use quantum-derived kernel representations as input features to classical learning algorithms.

## 5. Methodology

The experimental workflow consists of:

1. Dataset preparation and preprocessing.
2. Feature extraction and transformation.
3. Classical and quantum model construction.
4. Model training and evaluation.
5. Cross-validation and performance comparison.
6. Result analysis and visualization.

Where applicable, stratified cross-validation is used to evaluate model performance while maintaining class distributions across folds.

The RadioML experiments additionally investigate statistical and signal-derived features for modulation classification.

### Quantum Computing Approach

The quantum experiments investigate quantum feature maps and quantum kernel-based learning.

The RadioML benchmark uses a ZZFeatureMap-based quantum fidelity kernel with statevector simulation.

The kernel represents relationships between data samples through quantum-state similarities.

Qiskit and related machine learning libraries are used for quantum circuit construction and experimentation.

## 6. Experimental Results

The repository contains experiment-specific CSV files with model-level results and summary statistics.

Results are organized by dataset:

| Dataset | Results Directory |
|---|---|
| Ad Hoc | `results/AdHoc/` |
| Bars and Stripes | `results/BarsAndStripes/` |
| Bit Parity | `results/BitParity/` |
| Iris | `results/Iris/` |
| Ising | `results/Ising/` |
| Two Moons | `results/Moons/` |
| RadioML | `results/RadioML/` |

The results support comparisons of model performance across different learning problems.

### Key Research Observation

The experiments indicate that model performance depends on the dataset and learning task.

Quantum and hybrid approaches demonstrate competitive performance in certain experiments, while classical approaches perform better in others.

Therefore, the results do not establish a general quantum advantage over classical machine learning.

## 7. Research Limitations

Certain experiments have computational and methodological constraints.

In the RadioML benchmark, classical models use 22 extracted features and the complete outer training fold, whereas quantum and hybrid models use 8 selected features and a subset of 1,500 training samples per fold because of quantum-kernel computational costs.

Feature selection before inner cross-validation may also introduce optimism into hyperparameter-tuning scores.

Consequently, these experiments should be interpreted as exploratory comparisons rather than conclusive evidence of quantum advantage.

Future work should investigate:

- Matched training sample sizes.
- Consistent feature representations.
- Strictly nested feature selection.
- More efficient quantum kernel evaluation.
- Additional datasets and quantum hardware experiments.

## 8. Repository Structure

```text
comparative-cml-qml-benchmarking/
│
├── experiments/
│   ├── adhoc.py
│   ├── barsAndStripes.py
│   ├── bitparity.py
│   ├── clustering.py
│   ├── iris.py
│   ├── Ising.py
│   └── radioml10a.py
│
├── results/
│   ├── AdHoc/
│   ├── BarsAndStripes/
│   ├── BitParity/
│   ├── Iris/
│   ├── Ising/
│   ├── Moons/
│   └── RadioML/
│
├── datasets/
│   └── RadioML/
│
├── figures/
│
├── documentation/
│
├── visual.py
├── .gitignore
└── README.md
```

The RadioML dataset is stored locally and excluded from Git tracking because of its large file size.

## 9. Technologies Used

- Python
- Qiskit
- Qiskit Machine Learning
- Scikit-learn
- NumPy
- Pandas
- XGBoost
- LightGBM
- Matplotlib

## 10. Future Work

Potential directions for extending this research include:

- Evaluating additional quantum feature maps.
- Investigating noise-aware quantum machine learning.
- Comparing quantum simulation with real quantum hardware.
- Improving computational scalability.
- Conducting statistically rigorous comparisons across matched experimental settings.
- Exploring quantum approaches for communication signal classification.

## 11. Research Perspective

This project aims to contribute to a practical understanding of the current capabilities and limitations of quantum machine learning.

The central focus is not to demonstrate that quantum models always outperform classical models, but to investigate where quantum approaches may be useful, where they remain computationally expensive, and what methodological improvements are needed for fair comparisons.

---

**Project:** Experimental Comparison of Classical and Quantum Machine Learning Models

**Research Focus:** Classical ML | Quantum ML | Hybrid Quantum-Classical Learning