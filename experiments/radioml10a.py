import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.feature_selection import SelectKBest, mutual_info_classif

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

from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION  (benchmark protocol unchanged)
# ============================================================

RANDOM_STATE = 42
N_SPLITS = 5
QUANTUM_FEATURES = 8   # qubits; top-8 features chosen on training data
MODULATIONS = ["BPSK", "QPSK", "8PSK", "QAM16"]
SNR = 18

# --- Quantum-side improvements (training-side only) ---------
# Larger training subset (exact simulation makes this cheap).
QUANTUM_TRAIN_SIZE = 1500

# Hyper-parameters chosen by INNER cross-validation on the
# quantum training subset only -> no test-fold leakage.
BANDWIDTHS = [0.1, 0.25, 0.5, 1.0]   # feature scaling before ZZ map
REPS_GRID = [1, 2]                   # feature-map depth
C_GRID = [1.0, 10.0, 100.0]
INNER_FOLDS = 3

# ============================================================
# DATASET
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, "..", "RML2016.10a_dict.dat")

print("=" * 70)
print("RadioML 2016.10A - 8 MODEL CML/QML BENCHMARK (improved QML)")
print("=" * 70)

with open(DATASET_PATH, "rb") as f:
    data = pickle.load(f, encoding="latin1")


def extract_features(signal):
    I = signal[0]
    Q = signal[1]

    base = [
        np.mean(I), np.mean(Q),
        np.std(I), np.std(Q),
        np.max(I), np.max(Q),
        np.min(I), np.min(Q),
        np.sqrt(np.mean(I ** 2)), np.sqrt(np.mean(Q ** 2)),
        np.mean(I ** 2), np.mean(Q ** 2),
        np.var(I), np.var(Q)
    ]

    # Modulation-discriminating, rotation/gain-invariant features
    # (higher-order moments of the complex baseband signal).
    # |E[z^M]| peaks for M-PSK when M matches the order:
    # M=2 -> BPSK, M=4 -> QPSK, M=8 -> 8PSK.
    # Amplitude statistics separate QAM16 from the PSK family.
    z = I.astype(np.float64) + 1j * Q.astype(np.float64)
    a = np.abs(z)
    P = np.mean(a ** 2) + 1e-12
    a_mean = np.mean(a) + 1e-12
    a_std = np.std(a)

    extra = [
        np.abs(np.mean(z ** 2)) / P,
        np.abs(np.mean(z ** 4)) / P ** 2,
        np.abs(np.mean(z ** 8)) / P ** 4,
        np.abs(np.mean(z ** 2 * a ** 2)) / P ** 2,
        np.abs(np.mean(z ** 4 * a ** 2)) / P ** 3,
        np.mean(a ** 4) / P ** 2,
        np.mean(a ** 6) / P ** 3,
        a_std / a_mean,
        np.mean(((a - a_mean) / (a_std + 1e-12)) ** 3),
        np.mean(((a - a_mean) / (a_std + 1e-12)) ** 4),
    ]

    return base + extra


X, y = [], []
for modulation in MODULATIONS:
    key = (modulation, SNR)
    if key not in data:
        print(f"WARNING: {modulation} at SNR={SNR} not found.")
        continue
    signals = data[key]
    print(f"{modulation:8s} : {len(signals):,} samples")
    for signal in signals:
        X.append(extract_features(signal))
        y.append(modulation)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)

encoder = LabelEncoder()
y = encoder.fit_transform(y)

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
results = []


def calculate_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0)
    }


def create_classical_models():
    return {
        "SVM": SVC(kernel="rbf"),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, eval_metric="mlogloss", n_jobs=-1),
        "LightGBM": LGBMClassifier(
            n_estimators=100, learning_rate=0.1, num_leaves=31,
            random_state=RANDOM_STATE, verbosity=-1, n_jobs=-1)
    }


# ============================================================
# EXACT (NOISE-FREE) QUANTUM KERNEL
# ============================================================
# Same ZZFeatureMap fidelity kernel  k(x,x') = |<phi(x)|phi(x')>|^2
# as FidelityQuantumKernel, but computed from exact statevectors
# instead of 1024-shot sampling. This removes shot noise and
# cuts runtime from hours to seconds.

def embed(Xs, reps):
    fmap = ZZFeatureMap(
        feature_dimension=QUANTUM_FEATURES,
        reps=reps,
        entanglement="linear"
    )
    return np.array([
        Statevector(fmap.assign_parameters(list(x))).data for x in Xs
    ])


def fidelity_kernel(A, B):
    return np.abs(A.conj() @ B.T) ** 2


def select_hyperparams(Xq_train, y_train_q):
    """Inner CV (train subset only) over reps x bandwidth x C."""
    inner = StratifiedKFold(
        n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    best = (-1.0, None)
    for reps in REPS_GRID:
        for bw in BANDWIDTHS:
            S = embed(Xq_train * bw, reps)
            K = fidelity_kernel(S, S)
            for C in C_GRID:
                scores = []
                for tr, va in inner.split(K, y_train_q):
                    m = SVC(kernel="precomputed", C=C)
                    m.fit(K[np.ix_(tr, tr)], y_train_q[tr])
                    scores.append(
                        accuracy_score(
                            y_train_q[va], m.predict(K[np.ix_(va, tr)])))
                score = float(np.mean(scores))
                if score > best[0]:
                    best = (score, (reps, bw, C))
    return best


# ============================================================
# MAIN CROSS VALIDATION LOOP (unchanged protocol)
# ============================================================

print("\n" + "=" * 70)
print("STARTING 5-FOLD CROSS VALIDATION")
print("=" * 70)

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):

    print("\n" + "=" * 70)
    print(f"FOLD {fold}")
    print("=" * 70)

    X_train_raw, X_test_raw = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # ---------------- classical (unchanged) -----------------
    scaler_classical = StandardScaler()
    X_train_classical = scaler_classical.fit_transform(X_train_raw)
    X_test_classical = scaler_classical.transform(X_test_raw)

    for model_name, model in create_classical_models().items():
        start_time = time.perf_counter()
        model.fit(X_train_classical, y_train)
        predictions = model.predict(X_test_classical)
        elapsed = time.perf_counter() - start_time
        m = calculate_metrics(y_test, predictions)
        results.append({"Fold": fold, "Model": model_name, **m,
                        "Runtime_sec": elapsed})
        print(f"{model_name:15s} Accuracy = {m['Accuracy']:.4f} "
              f"| F1 = {m['F1']:.4f} | Time = {elapsed:.2f}s")

    # ---------------- quantum preprocessing -----------------
    # Fitted on training data only.
    scaler_quantum = StandardScaler()
    X_train_scaled = scaler_quantum.fit_transform(X_train_raw)
    X_test_scaled = scaler_quantum.transform(X_test_raw)

    # IMPROVEMENT 1: pick the most class-informative features
    # (mutual information, fitted on training data only) instead of
    # PCA, which keeps variance rather than class information.
    selector = SelectKBest(
        lambda Xs, ys: mutual_info_classif(
            Xs, ys, random_state=RANDOM_STATE),
        k=QUANTUM_FEATURES)
    X_train_pca = selector.fit_transform(X_train_scaled, y_train)
    X_test_pca = selector.transform(X_test_scaled)

    # Re-standardise so every qubit gets a comparable rotation range.
    scaler_pca = StandardScaler()
    X_train_pca = scaler_pca.fit_transform(X_train_pca)
    X_test_pca = scaler_pca.transform(X_test_pca)

    print(f"Selected feature indices: {selector.get_support(indices=True)}")

    qts = min(QUANTUM_TRAIN_SIZE, len(X_train_pca))
    X_train_q, _, y_train_q, _ = train_test_split(
        X_train_pca, y_train, train_size=qts,
        stratify=y_train, random_state=RANDOM_STATE)
    print(f"Quantum training samples: {len(X_train_q)}")

    # IMPROVEMENT 2: choose bandwidth / depth / C by inner CV.
    print("Selecting quantum-kernel hyper-parameters (inner CV)...")
    t0 = time.perf_counter()
    inner_score, (reps, bw, C) = select_hyperparams(X_train_q, y_train_q)
    print(f"Best: reps={reps}, bandwidth={bw}, C={C} "
          f"(inner acc {inner_score:.4f})")

    # IMPROVEMENT 3: exact, noise-free kernel.
    S_train = embed(X_train_q * bw, reps)
    S_test = embed(X_test_pca * bw, reps)
    K_train = fidelity_kernel(S_train, S_train)
    K_test = fidelity_kernel(S_test, S_train)
    kernel_time = time.perf_counter() - t0
    print(f"Quantum kernel + tuning time: {kernel_time:.2f}s")

    # ---------------- QSVC ----------------------------------
    t1 = time.perf_counter()
    qsvc = SVC(kernel="precomputed", C=C)
    qsvc.fit(K_train, y_train_q)
    qsvc_pred = qsvc.predict(K_test)
    qsvc_time = kernel_time + (time.perf_counter() - t1)
    m = calculate_metrics(y_test, qsvc_pred)
    results.append({"Fold": fold, "Model": "QSVC", **m,
                    "Runtime_sec": qsvc_time})
    print(f"QSVC           Accuracy = {m['Accuracy']:.4f} "
          f"| F1 = {m['F1']:.4f} | Time = {qsvc_time:.2f}s")

    # ---------------- QERF / QEXGB / QELGBM -----------------
    q_tree_models = {
        "QERF": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "QEXGB": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, eval_metric="mlogloss", n_jobs=-1),
        "QELGBM": LGBMClassifier(
            n_estimators=100, learning_rate=0.1, num_leaves=31,
            random_state=RANDOM_STATE, verbosity=-1, n_jobs=-1),
    }
    for name, model in q_tree_models.items():
        t2 = time.perf_counter()
        model.fit(K_train, y_train_q)
        pred = model.predict(K_test)
        total = kernel_time + (time.perf_counter() - t2)
        m = calculate_metrics(y_test, pred)
        results.append({"Fold": fold, "Model": name, **m,
                        "Runtime_sec": total})
        print(f"{name:15s}Accuracy = {m['Accuracy']:.4f} "
              f"| F1 = {m['F1']:.4f}")

# ============================================================
# RESULTS (unchanged)
# ============================================================

results_df = pd.DataFrame(results)
results_file = "radioml_8model_benchmark_results.csv"
results_df.to_csv(results_file, index=False)

summary = (
    results_df.groupby("Model")
    .agg(
        Average_Accuracy=("Accuracy", "mean"),
        Std_Accuracy=("Accuracy", "std"),
        Average_Precision=("Precision", "mean"),
        Average_Recall=("Recall", "mean"),
        Average_F1=("F1", "mean"),
        Average_Runtime_sec=("Runtime_sec", "mean"),
    )
    .reset_index()
    .sort_values(by="Average_Accuracy", ascending=False)
)

summary_file = "radioml_8model_benchmark_summary.csv"
summary.to_csv(summary_file, index=False)

print("\n" + "=" * 90)
print("FINAL RADIO ML 8-MODEL BENCHMARK")
print("=" * 90)
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nResults file : {results_file}")
print(f"Summary file : {summary_file}")