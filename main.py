import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Configurarea proiectului
DATA_PATH = os.path.join("data", "StudentPerformanceFactors.csv")

OUT_DIR = "outputs"
TABLE_DIR = os.path.join(OUT_DIR, "tables")
FIG_DIR = os.path.join(OUT_DIR, "figures")

TARGET_COL = "Exam_Score"

# Prag pentru alegerea lui k (varianță explicată cumulată)
CUMVAR_THRESHOLD = 0.80

# Câte PC-uri interpretăm în lucrare (cu top loadings + grafice)
N_INTERPRETED_PCS = 4


def ensure_dirs() -> None:
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)


def save_df(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def save_plot(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved: {path}")


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:

    """După One-Hot Encoding, setul de coloane se schimbă. Extragem numele finale ale feature-urilor pentru interpretarea loadings."""

    out: list[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        if hasattr(trans, "get_feature_names_out"):
            out.extend(list(trans.get_feature_names_out(cols)))
        else:
            out.extend(list(cols))
    return out


def main() -> None:
    ensure_dirs()

    # 1. Citirea datelor
    df = pd.read_csv(DATA_PATH)

    # Tratarea cazurilor în care lipsurile sunt spații / stringuri goale
    df = df.replace(r"^\s*$", np.nan, regex=True)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Nu există coloana țintă '{TARGET_COL}' în fișier. "f"Coloane disponibile: {df.columns.tolist()}")

    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # Raport lipsuri (celule + pe coloane)
    missing_cells = int(df.isna().sum().sum())
    miss = df.isna().sum().reset_index()
    miss.columns = ["Variable", "MissingCount"]
    miss["MissingPct"] = miss["MissingCount"] / len(df)
    save_df(miss, os.path.join(TABLE_DIR, "missing_values_report.csv"))
    print(f"Missing cells total: {missing_cells}")

    # 2. Separarea X și Y
    y = df[TARGET_COL].astype(float).values
    X = df.drop(columns=[TARGET_COL])

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    print(f"Numeric cols ({len(num_cols)}): {num_cols}")
    print(f"Categorical cols ({len(cat_cols)}): {cat_cols}")


    # 3. Preprocesare
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop"
    )

    # 4. PCA full -> explained variance
    pca_full = PCA()
    pipe_full = Pipeline(steps=[
        ("prep", preprocessor),
        ("pca", pca_full)
    ])

    scores_full = pipe_full.fit_transform(X)

    explained = pipe_full.named_steps["pca"].explained_variance_ratio_
    cum_explained = np.cumsum(explained)

    ev_df = pd.DataFrame({
        "PC": [f"PC{i}" for i in range(1, len(explained) + 1)],
        "ExplainedVarianceRatio": explained,
        "CumulativeExplainedVariance": cum_explained
    })
    save_df(ev_df, os.path.join(TABLE_DIR, "pca_explained_variance.csv"))

    # Alegerea lui k la prag
    if np.any(cum_explained >= CUMVAR_THRESHOLD):
        k = int(np.argmax(cum_explained >= CUMVAR_THRESHOLD) + 1)
    else:
        k = min(10, len(explained))

    print(f"Chosen k (cumvar >= {CUMVAR_THRESHOLD:.2f}): {k} "
          f"(cumvar={cum_explained[k-1]:.4f})")

    # Scree plot (primele 20)
    n_show = min(20, len(explained))
    x = np.arange(1, n_show + 1)

    plt.figure(figsize=(9, 4))
    plt.plot(x, explained[:n_show], marker="o")
    plt.title("Scree plot (primele 20 componente)")
    plt.xlabel("Componentă principală")
    plt.ylabel("Proporția varianței explicate")
    save_plot(os.path.join(FIG_DIR, "scree_plot_first20.png"))

    # Cumulative plot (primele 20)
    plt.figure(figsize=(9, 4))
    plt.plot(x, cum_explained[:n_show], marker="o")
    plt.title("Varianță explicată cumulată (primele 20 componente)")
    plt.xlabel("Număr componente")
    plt.ylabel("Varianță cumulată")
    plt.ylim(0, 1.01)
    save_plot(os.path.join(FIG_DIR, "cumulative_variance_first20.png"))

    # 5. PCA cu k componente (loadings + scoruri)
    pca_k = PCA(n_components=k)
    pipe_k = Pipeline(steps=[
        ("prep", preprocessor),
        ("pca", pca_k)
    ])

    scores_k = pipe_k.fit_transform(X)

    # Feature names după One-Hot
    prep_fitted = pipe_k.named_steps["prep"]
    feature_names = get_feature_names(prep_fitted)

    # Loadings: features x componente
    loadings = pipe_k.named_steps["pca"].components_.T
    load_df = pd.DataFrame(
        loadings,
        index=feature_names,
        columns=[f"PC{i}" for i in range(1, k + 1)]
    ).reset_index(names="Feature")

    save_df(load_df, os.path.join(TABLE_DIR, f"pca_loadings_{k}components.csv"))


    # 6) Top loadings pentru PC1..PCn (interpretare)
    n_pcs = min(N_INTERPRETED_PCS, k)
    top_rows = []

    for pc_i in range(1, n_pcs + 1):
        pc_name = f"PC{pc_i}"

        tmp = load_df[["Feature", pc_name]].copy()
        tmp["AbsLoading"] = tmp[pc_name].abs()
        tmp = tmp.sort_values("AbsLoading", ascending=False).head(15)
        tmp.insert(0, "Componenta", pc_name)
        top_rows.append(tmp.drop(columns=["AbsLoading"]))

        # Plot top 10 (barh)
        tmp_plot = tmp.head(10).iloc[::-1]
        plt.figure(figsize=(9, 5))
        plt.barh(tmp_plot["Feature"], tmp_plot[pc_name].values)
        plt.title(f"Top încărcături (loadings) – {pc_name}")
        plt.xlabel("Loading (semnul indică direcția)")
        plt.ylabel("Variabilă")
        save_plot(os.path.join(FIG_DIR, f"top_loadings_{pc_name.lower()}.png"))

    top_load_df = pd.concat(top_rows, ignore_index=True)
    save_df(top_load_df, os.path.join(TABLE_DIR, f"pca_top_loadings_pc1_pc{n_pcs}.csv"))

    # 7. Corelația scorurilor PCA cu Exam_Score
    corrs = []
    for i in range(k):
        r = np.corrcoef(scores_k[:, i], y)[0, 1]
        corrs.append(r)

    corr_df = pd.DataFrame({
        "PC": [f"PC{i}" for i in range(1, k + 1)],
        "CorrWithExamScore": corrs,
        "AbsCorr": np.abs(corrs)
    }).sort_values("AbsCorr", ascending=False)

    save_df(corr_df, os.path.join(TABLE_DIR, f"pca_score_correlations_with_exam_score_k{k}.csv"))

    best_pc = str(corr_df.iloc[0]["PC"])
    best_r = float(corr_df.iloc[0]["CorrWithExamScore"])
    best_pc_index = int(best_pc.replace("PC", "")) - 1

    print(f"PC cu corelația maximă (abs) cu Exam_Score: {best_pc} (r={best_r:.3f})")

    # 8. Scatter PC1 vs PC2 (quartile Exam_Score)
    if k >= 2:
        scores_df = pd.DataFrame(scores_k[:, :2], columns=["PC1", "PC2"])
        scores_df["Exam_Score"] = y

        quart = pd.qcut(scores_df["Exam_Score"], q=4, labels=["Q1 mic", "Q2", "Q3", "Q4 mare"])

        plt.figure(figsize=(7, 6))
        for label in quart.unique():
            mask = (quart == label)
            plt.scatter(
                scores_df.loc[mask, "PC1"],
                scores_df.loc[mask, "PC2"],
                s=18,
                label=str(label),
                alpha=0.75
            )
        plt.title("Spațiul PCA (PC1 vs PC2), colorat pe quartile de Exam_Score")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.legend(title="Exam_Score")
        save_plot(os.path.join(FIG_DIR, "pc1_pc2_scatter_quartiles.png"))


    # 9. Plot best PC vs Exam_Score
    plt.figure(figsize=(7, 5))
    plt.scatter(scores_k[:, best_pc_index], y, s=18, alpha=0.75)
    plt.title(f"{best_pc} vs Exam_Score (r={best_r:.3f})")
    plt.xlabel(best_pc)
    plt.ylabel("Exam_Score")
    save_plot(os.path.join(FIG_DIR, f"{best_pc.lower()}_vs_exam_score.png"))

    # 10. Salvarea scorurilor PCA (primele 10) + Exam_Score
    n_scores_save = min(10, k)
    scores_out = pd.DataFrame(scores_k[:, :n_scores_save], columns=[f"PC{i}" for i in range(1, n_scores_save + 1)])
    scores_out[TARGET_COL] = y
    save_df(scores_out, os.path.join(TABLE_DIR, f"pca_scores_first{n_scores_save}.csv"))


    # 11. Statistici descriptive numerice
    desc = df.select_dtypes(include=["number"]).describe().T.reset_index().rename(columns={"index": "Variable"})
    save_df(desc, os.path.join(TABLE_DIR, "descriptive_stats_numeric.csv"))


if __name__ == "__main__":
    main()
