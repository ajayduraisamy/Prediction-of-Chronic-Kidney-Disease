
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from xgboost import XGBClassifier

import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# =========================
# 1. CONFIG
# =========================


DATA_PATH = "ckd.csv"

BEST_MODEL_PATH = "best_ckd_model.pkl"


# =========================
# 2. TRAINING + EVAL LOGIC
# =========================

def load_and_preprocess_data(csv_path: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if "ckd_status" not in df.columns:
        raise ValueError("Column 'ckd_status' not found in dataset.")

    
    if df["ckd_status"].dtype == "object":
        df["ckd_status"] = df["ckd_status"].str.strip().str.lower()
        df["ckd_status"] = df["ckd_status"].map({"ckd": 1, "notckd": 0})
    
    if df["ckd_status"].isna().any():
        raise ValueError("Label column 'ckd_status' has unknown values. Use 'ckd' or 'notckd'.")

    X = df.drop("ckd_status", axis=1)
    y = df["ckd_status"]

    
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    # Preprocessor
    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return X, y, preprocessor


def train_all_models(csv_path: str):
    X, y, preprocessor = load_and_preprocess_data(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            probability=True,
            random_state=42,
        ),
    }

    results = []

    best_model_name = None
    best_f1 = -1.0
    best_pipeline = None
    best_metrics = None

    for name, clf in models.items():
        print(f"Training model: {name} ...")
        model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("clf", clf),
            ]
        )

        model.fit(X_train, y_train)

        
        y_pred = model.predict(X_test)

        
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except Exception:
            
            try:
                y_proba = model.decision_function(X_test)
            except Exception:
                y_proba = None

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan

        results.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1": f1,
                "ROC_AUC": roc,
            }
        )

    
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_pipeline = model
            best_metrics = {
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1": f1,
                "ROC_AUC": roc,
            }

    # Save best model pipeline
    if best_pipeline is not None:
        with open(BEST_MODEL_PATH, "wb") as f:
            pickle.dump(best_pipeline, f)
        print(f" Best model '{best_model_name}' saved to {BEST_MODEL_PATH}")

    results_df = pd.DataFrame(results)
    return results_df, best_model_name, best_metrics


# =========================
# 3. TKINTER GUI + GRAPHS
# =========================

class CKDResultsApp:
    def __init__(self, master, results_df, best_model_name, best_metrics):
        self.master = master
        self.master.title("CKD ML Model Comparison")
        self.master.geometry("1000x700")

        self.results_df = results_df
        self.best_model_name = best_model_name
        self.best_metrics = best_metrics

        
        top_frame = tk.Frame(master)
        top_frame.pack(fill=tk.X, padx=10, pady=10)

        lbl_title = tk.Label(
            top_frame,
            text="Chronic Kidney Disease - ML Model Evaluation",
            font=("Arial", 16, "bold"),
        )
        lbl_title.pack()

        lbl_best = tk.Label(
            top_frame,
            text=f"Best Model: {best_model_name} "
                 f"(Accuracy: {best_metrics['Accuracy']:.3f}, "
                 f"F1: {best_metrics['F1']:.3f}, "
                 f"Recall: {best_metrics['Recall']:.3f})",
            font=("Arial", 12),
            fg="darkgreen",
        )
        lbl_best.pack(pady=5)

        
        mid_frame = tk.Frame(master)
        mid_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        columns = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
        self.tree = ttk.Treeview(mid_frame, columns=columns, show="headings", height=6)

        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=130, anchor=tk.CENTER)

        for _, row in self.results_df.iterrows():
            self.tree.insert(
                "",
                tk.END,
                values=[
                    row["Model"],
                    f"{row['Accuracy']:.3f}",
                    f"{row['Precision']:.3f}",
                    f"{row['Recall']:.3f}",
                    f"{row['F1']:.3f}",
                    f"{row['ROC_AUC']:.3f}" if not np.isnan(row["ROC_AUC"]) else "nan",
                ],
            )

        self.tree.pack(fill=tk.X, pady=5)

        
        bottom_frame = tk.Frame(master)
        bottom_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.draw_metrics_graph(bottom_frame)

    
        status = tk.Label(
            master,
            text=f"Dataset: {os.path.basename(DATA_PATH)} | "
                 f"Best model saved to: {BEST_MODEL_PATH}",
            bd=1,
            relief=tk.SUNKEN,
            anchor=tk.W,
        )
        status.pack(side=tk.BOTTOM, fill=tk.X)

    def draw_metrics_graph(self, parent):
        
        models = self.results_df["Model"].tolist()
        f1_scores = self.results_df["F1"].tolist()
        recalls = self.results_df["Recall"].tolist()

        x = np.arange(len(models))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        rects1 = ax.bar(x - width / 2, f1_scores, width, label="F1-score")
        rects2 = ax.bar(x + width / 2, recalls, width, label="Recall")

        ax.set_ylabel("Score")
        ax.set_title("F1-score and Recall by Model")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15)
        ax.set_ylim(0, 1.05)
        ax.legend()

        
        for rect in rects1 + rects2:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)




def main():
    try:
        results_df, best_model_name, best_metrics = train_all_models(DATA_PATH)
    except Exception as e:
        print(f"Error while training: {e}")
        messagebox.showerror("Error", f"Error while training models:\n{e}")
        return

    print("\nModel Comparison:")
    print(results_df)

    root = tk.Tk()
    app = CKDResultsApp(root, results_df, best_model_name, best_metrics)
    root.mainloop()


if __name__ == "__main__":
    main()
