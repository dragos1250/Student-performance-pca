<h1 align="center">🎓 Student Performance PCA 🎓</h1>

An exploratory multivariate data analysis project applying **Principal Component Analysis (PCA)** to examine latent dimensions behind student academic performance. Built in **Python** (`scikit-learn`, `pandas`, `NumPy`, `Matplotlib`) for the Software Development for Data Analysis course at the Bucharest University of Economic Studies (ASE)[cite: 12, 13].

## Dataset & Preprocessing

The analysis uses the public **Student Performance Factors** dataset (`data/StudentPerformanceFactors.csv`), containing **6,607 student records** and **20 variables** (19 explanatory features + target `Exam_Score`)[cite: 12, 13]:

* **Target variable (excluded from PCA, used for post-hoc correlation):** `Exam_Score`[cite: 12, 13]
* **Numeric features (6):** `Hours_Studied`, `Attendance`, `Sleep_Hours`, `Previous_Scores`, `Tutoring_Sessions`, `Physical_Activity`[cite: 12, 13]
* **Categorical features (13):** `Parental_Involvement`, `Access_to_Resources`, `Extracurricular_Activities`, `Motivation_Level`, `Internet_Access`, `Family_Income`, `Teacher_Quality`, `School_Type`, `Peer_Influence`, `Learning_Disabilities`, `Parental_Education_Level`, `Distance_from_Home`, `Gender`[cite: 12, 13]

### Preprocessing Pipeline (`ColumnTransformer`)

1. **Missing Value Imputation (235 missing cells across 3 columns):**
   * `Parental_Education_Level`: 90 missing (1.36%) — mode imputation (`most_frequent`)[cite: 12, 13]
   * `Teacher_Quality`: 78 missing (1.18%) — mode imputation (`most_frequent`)[cite: 12, 13]
   * `Distance_from_Home`: 67 missing (1.01%) — mode imputation (`most_frequent`)[cite: 12, 13]
   * Numeric features: median imputation (`median`)[cite: 12, 13]
2. **Categorical Encoding:** `OneHotEncoder` expands the 13 categorical variables into 34 binary indicators, yielding **40 total features** (6 numeric + 34 encoded)[cite: 12, 13].
3. **Standardization:** Z-score scaling (`StandardScaler`) applied to numeric features so variance-based extraction is not dominated by scale differences[cite: 12, 13].

## Key Findings

* **Multidimensional Structure:** Using an **80% cumulative explained variance threshold**, **`k = 16` principal components** are retained (**81.22%** variance), while the first 20 components explain **89.92%** of total variance[cite: 12, 13].
* **Interpreted Dimensions (`PC1`–`PC4`):**
  * **PC1 (8.38% variance):** Driven by `Hours_Studied` (-0.514), `Previous_Scores` (-0.507), `Attendance` (0.495), and `Tutoring_Sessions` (0.455) — combining study effort, prior performance, and academic support[cite: 12].
  * **PC2 (8.20% variance):** Contrasts lifestyle habits (`Physical_Activity` 0.654, `Sleep_Hours` 0.447) against academic indicators (`Attendance` -0.428, `Previous_Scores` -0.392)[cite: 12].
  * **PC3 (8.12% variance):** Led by `Sleep_Hours` (-0.640), `Physical_Activity` (0.454), `Tutoring_Sessions` (0.434), and `Previous_Scores` (0.409)[cite: 12].
  * **PC4 (7.88% variance):** Dominated by `Hours_Studied` (0.783), `Attendance` (0.492), and `Tutoring_Sessions` (0.329) — representing direct academic engagement[cite: 12].
* **Correlation with `Exam_Score` (`k = 16`):**

| Component | Pearson $r$ | $|r|$ | Interpretation |
| --- | ---: | ---: | --- |
| **PC4** | **0.677** | **0.677** | Direct academic engagement (`Hours_Studied`, `Attendance`) |
| **PC2** | -0.278 | 0.278 | Lifestyle routine vs. academic attendance/prior scores |
| **PC6** | -0.216 | 0.216 | Secondary socio-educational variation |
| **PC13** | -0.117 | 0.117 | Minor latent component |
| **PC15** | 0.106 | 0.106 | Minor latent component |
| **PC3** | 0.079 | 0.079 | Sleep & physical activity routine[cite: 12] |

![Scree Plot](outputs/figures/scree_plot_first20.png)

![PC4 vs Exam Score](outputs/figures/pc4_vs_exam_score.png)

## Generated Outputs

Running `main.py` reproduces all tables and charts in `outputs/`:

| Directory | Generated Files |
| --- | --- |
| `outputs/tables/` | `missing_values_report.csv`, `descriptive_stats_numeric.csv`, `pca_explained_variance.csv`, `pca_loadings_16components.csv`, `pca_top_loadings_pc1_pc4.csv`, `pca_score_correlations_with_exam_score_k16.csv`, `pca_scores_first10.csv`[cite: 13] |
| `outputs/figures/` | `scree_plot_first20.png`, `cumulative_variance_first20.png`, `top_loadings_pc1.png`–`top_loadings_pc4.png`, `pc1_pc2_scatter_quartiles.png`, `pc4_vs_exam_score.png`[cite: 13] |

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place `StudentPerformanceFactors.csv` inside `data/` and run:
   ```bash
   python main.py
   ```
