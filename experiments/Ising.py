import numpy as np
import pandas as pd
import time

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from qiskit.primitives import StatevectorSampler
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.state_fidelities import ComputeUncompute


# ============================================================
# ISING DATASET
# 8-MODEL CLASSICAL vs QUANTUM-ENHANCED BENCHMARK
# ============================================================

print("=" * 70)
print("Ising Dataset - 8 Model Benchmark")
print("=" * 70)


# ============================================================
# 1. Generate Ising Dataset
# ============================================================

np.random.seed(42)


def generate_ising_data(n_samples, n_spins):

    X = []
    y = []

    for _ in range(n_samples):

        # 0 = Ordered / Ferromagnetic
        # 1 = Disordered / Paramagnetic
        label = np.random.randint(2)

        y.append(label)

        if label == 0:

            # Ordered phase
            base_state = np.random.randint(2)

            spins = [
                base_state
                if np.random.rand() > 0.1
                else 1 - base_state
                for _ in range(n_spins)
            ]

        else:

            # Disordered phase
            spins = np.random.randint(
                2,
                size=n_spins
            )

        X.append(spins)

    return np.array(X), np.array(y)


# ============================================================
# 2. Dataset Parameters
# ============================================================

n_qubits = 9
n_samples = 200

print("\nGenerating Ising dataset...")

X, y = generate_ising_data(
    n_samples,
    n_qubits
)

print("Total Samples     :", len(X))
print("Feature Dimension :", X.shape[1])
print("Number of Classes :", len(np.unique(y)))


# ============================================================
# 3. Quantum Configuration
# ============================================================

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
# 4. 5-Fold Stratified Cross Validation
# ============================================================

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# 5. Result Storage
# ============================================================

results = []


# ============================================================
# 6. Cross Validation
# ============================================================

print("\nStarting 5-Fold Cross Validation...")


for fold, (train_idx, test_idx) in enumerate(
    skf.split(X, y),
    1
):

    print("\n" + "=" * 65)
    print(f"FOLD {fold}")
    print("=" * 65)


    # --------------------------------------------------------
    # Train/Test Split
    # --------------------------------------------------------

    X_train_raw = X[train_idx]
    X_test_raw = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]


    # ========================================================
    # Scaling
    # ========================================================

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train_raw
    )

    X_test = scaler.transform(
        X_test_raw
    )


    # ========================================================
    # 1. SVM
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
    # 2. QUANTUM KERNEL
    # ========================================================

    print("\n[Quantum] Computing quantum kernel matrices...")

    kernel_start = time.time()

    quantum_train_kernel = quantum_kernel.evaluate(
        X_train
    )

    quantum_test_kernel = quantum_kernel.evaluate(
        X_test,
        X_train
    )

    quantum_kernel_time = time.time() - kernel_start

    print(
        f"Quantum Kernel Time : "
        f"{quantum_kernel_time:.4f} sec"
    )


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

    # Include quantum kernel computation
    total_qsvc_time = elapsed + quantum_kernel_time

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
        total_qsvc_time
    ])

    print(f"QSVC Accuracy : {accuracy:.4f}")
    print(f"QSVC Precision: {precision:.4f}")
    print(f"QSVC Recall   : {recall:.4f}")
    print(f"QSVC F1       : {f1:.4f}")
    print(f"QSVC Time     : {total_qsvc_time:.4f} sec")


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

    print("\n[4/8] Training Quantum-Enhanced Random Forest...")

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
# 7. Fold-Wise Results DataFrame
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
# 8. Save Fold-Wise Results
# ============================================================

results_df.to_csv(
    "ising_8model_benchmark_results.csv",
    index=False
)

print(
    "\nFold-wise results saved to "
    "ising_8model_benchmark_results.csv"
)


# ============================================================
# 9. Generate Summary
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
# 10. Preserve Standard 8-Model Ordering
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
# 11. Save Summary
# ============================================================

summary_df.to_csv(
    "ising_8model_benchmark_summary.csv",
    index=False
)


# ============================================================
# 12. Display Final Results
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


# ============================================================
# 13. Completion
# ============================================================

print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print("1. ising_8model_benchmark_results.csv")
print("2. ising_8model_benchmark_summary.csv")

print("\nBenchmark Completed Successfully.")