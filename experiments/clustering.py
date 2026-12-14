import numpy as np
import pandas as pd
import time

from sklearn.datasets import make_moons
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from qiskit.primitives import StatevectorSampler
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.state_fidelities import ComputeUncompute


# ============================================================
# MOONS 8-MODEL QUANTUM vs CLASSICAL BENCHMARK
# ============================================================

print("=" * 70)
print("Moons 8-Model Classical vs Quantum-Enhanced ML Benchmark")
print("=" * 70)


# ============================================================
# 1. Generate Moons Dataset
# ============================================================

n_samples = 200

X, y = make_moons(
    n_samples=n_samples,
    noise=0.15,
    random_state=42
)

print("\nDataset Loaded Successfully")
print("Total Samples     :", len(X))
print("Feature Dimension :", X.shape[1])
print("Classes           :", len(np.unique(y)))


# ============================================================
# 2. Quantum Feature Map
# ============================================================

n_qubits = X.shape[1]

print("\nQuantum Configuration")
print("Number of Qubits :", n_qubits)
print("Feature Map      : ZZFeatureMap")
print("Repetitions      : 2")
print("Entanglement     : Linear")


sampler = StatevectorSampler()

fidelity = ComputeUncompute(
    sampler=sampler
)

feature_map = ZZFeatureMap(
    feature_dimension=n_qubits,
    reps=2,
    entanglement="linear"
)

quantum_kernel = FidelityQuantumKernel(
    fidelity=fidelity,
    feature_map=feature_map
)


# ============================================================
# 3. 5-Fold Stratified Cross Validation
# ============================================================

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# 4. Result Storage
# ============================================================

models = [
    "SVM",
    "QSVC",
    "Random Forest",
    "Quantum-Enhanced RF",
    "XGBoost",
    "Quantum-Enhanced XGBoost",
    "LightGBM",
    "Quantum-Enhanced LightGBM"
]

results = []

fold_results = []


# ============================================================
# 5. Cross Validation
# ============================================================

print("\nStarting 5-Fold Cross Validation...")


for fold, (train_idx, test_idx) in enumerate(
    skf.split(X, y),
    1
):

    print("\n" + "=" * 60)
    print(f"FOLD {fold}")
    print("=" * 60)


    # --------------------------------------------------------
    # Split data
    # --------------------------------------------------------

    X_train_raw = X[train_idx]
    X_test_raw = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]


    # --------------------------------------------------------
    # IMPORTANT:
    # Fit scaler ONLY on training data
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train_raw
    )

    X_test = scaler.transform(
        X_test_raw
    )


    # ========================================================
    # 1. CLASSICAL SVM
    # ========================================================

    print("\n[1/8] Training SVM...")

    svm = SVC(
        kernel="rbf"
    )

    start = time.time()

    svm.fit(
        X_train,
        y_train
    )

    pred = svm.predict(
        X_test
    )

    elapsed = time.time() - start

    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    results.append([
        fold,
        "SVM",
        accuracy,
        precision,
        recall,
        f1,
        elapsed
    ])

    print(f"SVM Accuracy  : {accuracy:.4f}")
    print(f"SVM Precision : {precision:.4f}")
    print(f"SVM Recall    : {recall:.4f}")
    print(f"SVM F1        : {f1:.4f}")
    print(f"SVM Time      : {elapsed:.4f} sec")


    # ========================================================
    # 2. QSVC
    # ========================================================

    print("\n[2/8] Training QSVC...")

    qsvc = QSVC(
        quantum_kernel=quantum_kernel
    )

    start = time.time()

    qsvc.fit(
        X_train,
        y_train
    )

    pred = qsvc.predict(
        X_test
    )

    elapsed = time.time() - start

    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    results.append([
        fold,
        "QSVC",
        accuracy,
        precision,
        recall,
        f1,
        elapsed
    ])

    print(f"QSVC Accuracy : {accuracy:.4f}")
    print(f"QSVC Precision: {precision:.4f}")
    print(f"QSVC Recall   : {recall:.4f}")
    print(f"QSVC F1       : {f1:.4f}")
    print(f"QSVC Time     : {elapsed:.4f} sec")


    # ========================================================
    # 3. RANDOM FOREST
    # ========================================================

    print("\n[3/8] Training Random Forest...")

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    start = time.time()

    rf.fit(
        X_train,
        y_train
    )

    pred = rf.predict(
        X_test
    )

    elapsed = time.time() - start

    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    results.append([
        fold,
        "Random Forest",
        accuracy,
        precision,
        recall,
        f1,
        elapsed
    ])

    print(f"RF Accuracy  : {accuracy:.4f}")
    print(f"RF Precision : {precision:.4f}")
    print(f"RF Recall    : {recall:.4f}")
    print(f"RF F1        : {f1:.4f}")
    print(f"RF Time      : {elapsed:.4f} sec")


    # ========================================================
    # 4. QUANTUM-ENHANCED RANDOM FOREST
    # ========================================================

    print("\n[4/8] Generating Quantum Kernel for QERF...")

    start = time.time()

    quantum_train_kernel = quantum_kernel.evaluate(
        X_train
    )

    quantum_test_kernel = quantum_kernel.evaluate(
        X_test,
        X_train
    )

    quantum_kernel_time = time.time() - start


    print(
        f"Quantum Kernel Generation Time : "
        f"{quantum_kernel_time:.4f} sec"
    )


    qrf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    start = time.time()

    qrf.fit(
        quantum_train_kernel,
        y_train
    )

    pred = qrf.predict(
        quantum_test_kernel
    )

    elapsed = (
        time.time()
        - start
        + quantum_kernel_time
    )

    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    results.append([
        fold,
        "Quantum-Enhanced RF",
        accuracy,
        precision,
        recall,
        f1,
        elapsed
    ])

    print(f"QERF Accuracy  : {accuracy:.4f}")
    print(f"QERF Precision : {precision:.4f}")
    print(f"QERF Recall    : {recall:.4f}")
    print(f"QERF F1        : {f1:.4f}")
    print(f"QERF Time      : {elapsed:.4f} sec")


    # ========================================================
    # 5. XGBOOST
    # ========================================================

    print("\n[5/8] Training XGBoost...")

    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        random_state=42,
        eval_metric="logloss"
    )

    start = time.time()

    xgb.fit(
        X_train,
        y_train
    )

    pred = xgb.predict(
        X_test
    )

    elapsed = time.time() - start

    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    results.append([
        fold,
        "XGBoost",
        accuracy,
        precision,
        recall,
        f1,
        elapsed
    ])

    print(f"XGB Accuracy  : {accuracy:.4f}")
    print(f"XGB Precision : {precision:.4f}")
    print(f"XGB Recall    : {recall:.4f}")
    print(f"XGB F1        : {f1:.4f}")
    print(f"XGB Time      : {elapsed:.4f} sec")


    # ========================================================
    # 6. QUANTUM-ENHANCED XGBOOST
    # ========================================================

    print("\n[6/8] Training Quantum-Enhanced XGBoost...")

    qxgb = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        random_state=42,
        eval_metric="logloss"
    )

    start = time.time()

    qxgb.fit(
        quantum_train_kernel,
        y_train
    )

    pred = qxgb.predict(
        quantum_test_kernel
    )

    elapsed = (
        time.time()
        - start
        + quantum_kernel_time
    )

    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    results.append([
        fold,
        "Quantum-Enhanced XGBoost",
        accuracy,
        precision,
        recall,
        f1,
        elapsed
    ])

    print(f"QEXGB Accuracy  : {accuracy:.4f}")
    print(f"QEXGB Precision : {precision:.4f}")
    print(f"QEXGB Recall    : {recall:.4f}")
    print(f"QEXGB F1        : {f1:.4f}")
    print(f"QEXGB Time      : {elapsed:.4f} sec")


    # ========================================================
    # 7. LIGHTGBM
    # ========================================================

    print("\n[7/8] Training LightGBM...")

    lgbm = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=-1,
        random_state=42,
        verbosity=-1
    )

    start = time.time()

    lgbm.fit(
        X_train,
        y_train
    )

    pred = lgbm.predict(
        X_test
    )

    elapsed = time.time() - start

    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    results.append([
        fold,
        "LightGBM",
        accuracy,
        precision,
        recall,
        f1,
        elapsed
    ])

    print(f"LGBM Accuracy  : {accuracy:.4f}")
    print(f"LGBM Precision : {precision:.4f}")
    print(f"LGBM Recall    : {recall:.4f}")
    print(f"LGBM F1        : {f1:.4f}")
    print(f"LGBM Time      : {elapsed:.4f} sec")


    # ========================================================
    # 8. QUANTUM-ENHANCED LIGHTGBM
    # ========================================================

    print("\n[8/8] Training Quantum-Enhanced LightGBM...")

    qlgbm = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=-1,
        random_state=42,
        verbosity=-1
    )

    start = time.time()

    qlgbm.fit(
        quantum_train_kernel,
        y_train
    )

    pred = qlgbm.predict(
        quantum_test_kernel
    )

    elapsed = (
        time.time()
        - start
        + quantum_kernel_time
    )

    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted",
        zero_division=0
    )

    results.append([
        fold,
        "Quantum-Enhanced LightGBM",
        accuracy,
        precision,
        recall,
        f1,
        elapsed
    ])

    print(f"QELGBM Accuracy  : {accuracy:.4f}")
    print(f"QELGBM Precision : {precision:.4f}")
    print(f"QELGBM Recall    : {recall:.4f}")
    print(f"QELGBM F1        : {f1:.4f}")
    print(f"QELGBM Time      : {elapsed:.4f} sec")


# ============================================================
# 6. Convert Results to DataFrame
# ============================================================

results_df = pd.DataFrame(
    results,
    columns=[
        "Fold",
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Runtime_sec"
    ]
)


# ============================================================
# 7. Save Fold-Wise Results
# ============================================================

results_df.to_csv(
    "moons_8model_benchmark_results.csv",
    index=False
)

print(
    "\nFold-wise results saved to "
    "moons_8model_benchmark_results.csv"
)


# ============================================================
# 8. Generate Summary
# ============================================================

summary_df = (
    results_df
    .groupby("Model")
    .agg(
        Average_Accuracy=("Accuracy", "mean"),
        Std_Accuracy=("Accuracy", "std"),
        Average_Precision=("Precision", "mean"),
        Average_Recall=("Recall", "mean"),
        Average_F1=("F1", "mean"),
        Average_Runtime_sec=("Runtime_sec", "mean")
    )
    .reset_index()
)


# ============================================================
# 9. Arrange Model Order
# ============================================================

model_order = [
    "SVM",
    "QSVC",
    "Random Forest",
    "Quantum-Enhanced RF",
    "XGBoost",
    "Quantum-Enhanced XGBoost",
    "LightGBM",
    "Quantum-Enhanced LightGBM"
]

summary_df["Model"] = pd.Categorical(
    summary_df["Model"],
    categories=model_order,
    ordered=True
)

summary_df = summary_df.sort_values(
    "Model"
)


# ============================================================
# 10. Save Summary
# ============================================================

summary_df.to_csv(
    "moons_8model_benchmark_summary.csv",
    index=False
)


# ============================================================
# 11. Display Final Results
# ============================================================

print("\n" + "=" * 70)
print("FINAL 8-MODEL RESULTS")
print("=" * 70)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print("1. moons_8model_benchmark_results.csv")
print("2. moons_8model_benchmark_summary.csv")

print("\nBenchmark Completed Successfully.")