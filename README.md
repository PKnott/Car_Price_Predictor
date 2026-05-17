# Car Price Prediction — End-to-End Machine Learning Project

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)
![pandas](https://img.shields.io/badge/pandas-data-green?logo=pandas)
![SHAP](https://img.shields.io/badge/SHAP-interpretability-red)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-yellow?logo=jupyter)

---

## Overview

An end-to-end machine learning project that builds and evaluates regression models to predict used car prices from a real-world UK car advert dataset (~402,000 listings). The project covers the complete data science workflow — raw data exploration, systematic cleaning, feature engineering, baseline modelling, advanced ensemble methods, and model interpretability — with every decision grounded in what the data actually shows.

> **The core finding:** Car prices are determined first by *what you're buying* (make and model), then by *how old it is* (depreciation), and finally by *how much it's been driven* (usage). Everything else — colour, fuel type, body style — is largely noise once those three factors are accounted for.

---

## Skills Showcased

| Area | Techniques |
|---|---|
| **Data Engineering** | Large-scale cleaning (400k+ rows), missing value imputation, domain-specific validation (UK reg codes), IQR outlier removal |
| **Feature Engineering** | Log & cube-root transforms, target encoding, luxury brand classification, derived features (vehicle age, eco flag) |
| **Statistical Analysis** | Distribution analysis, Pearson correlation, categorical association testing, quantitative–categorical violin analysis |
| **Machine Learning** | Decision Trees, Linear Regression, K-Nearest Neighbours, Random Forest, Histogram Gradient Boosting, Stacking, Voting ensembles |
| **Hyperparameter Tuning** | GridSearchCV, 5-fold cross-validation |
| **Feature Selection** | SelectKBest (f_regression), Recursive Feature Elimination, Sequential Forward Selection |
| **Model Interpretability** | SHAP (TreeExplainer, beeswarm, dependence, decision plots), permutation importance, partial dependence |
| **Dimensionality Reduction** | PCA, MDS, Isomap, t-SNE |
| **Clustering** | K-Means, Agglomerative, DBSCAN (used as engineered features) |

---

## Dataset

- **~402,000** UK car listings across all major manufacturers
- **12 raw features:** make, model, mileage, fuel type, body type, colour, year of registration, registration code, vehicle condition, price, crossover flag, public reference
- **Target variable:** `price` — log-transformed during modelling to handle right-skew
- Raw data is included in `Data/adverts.csv` — no download required

---

## Repository Structure

```
Car_Price_Predictor/
├── Data/
│   └── adverts.csv                       # Raw car advert dataset (~402k listings, 31 MB)
├── images/                               # Visualisations extracted from EDA
├── Notebooks/
│   ├── EDA.ipynb                         # Exploratory data analysis & feature engineering
│   ├── Initial_Machine_Learning.ipynb    # Baseline ML models with tuning
│   └── Advanced Machine Learning.ipynb  # Ensembles, SHAP, dimensionality reduction
├── requirements.txt
└── README.md
```

---

## Setup & Usage

> Run notebooks in order: **EDA → Initial ML → Advanced ML**

```bash
git clone <repo-url>
cd Car_Price_Predictor

python -m venv venv
source venv/bin/activate        # Mac / Linux
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
jupyter notebook
```

**Dependency notes:**
- **pandas 2.2.2 is pinned in `requirements.txt`** — pandas 3.x introduced breaking changes incompatible with this code. Always install via `pip install -r requirements.txt` inside a virtual environment to get the correct version.
- `dtreeviz` requires **Graphviz** at the system level (separate to the pip package):
  - **Mac:** `brew install graphviz`
  - **Linux:** `sudo apt-get install graphviz`
  - **Windows:** installer at [graphviz.org/download](https://graphviz.org/download/)
- Python **3.10+** recommended — developed on Python 3.12

---

## The Story: What the Data Revealed

### Notebook 1 — Exploratory Data Analysis (`EDA.ipynb`)

#### Starting Point: 402,000 Raw Listings

The raw dataset contains 402,005 UK car listings spanning dozens of manufacturers, every major body type, and vehicles registered from the 1920s to 2021. Before any modelling, a thorough data audit was required.

The quantitative variables (price, mileage, year) all showed significant right-skew and outlier contamination. Cleaning decisions were motivated by the data, not arbitrary thresholds.

---

#### Cleaning: Dealing with a Messy Real-World Dataset

Eight targeted cleaning steps were applied in sequence:

| Step | Issue | Approach |
|---|---|---|
| Duplicate removal | Identical listings inflate training data | Exact match deduplication |
| Invalid year filtering | Registrations before 1920 are data errors | Remove |
| Registration code validation | UK reg codes follow strict format rules | Invalid codes removed |
| Reg code ↔ year mismatch | UK reg codes *encode* the registration year — mismatches indicate errors | Correct using reg system rules |
| Missing year imputation | USED cars missing year | Fill from reg code lookup dictionary |
| NEW vehicle year imputation | NEW cars missing year | Set to dataset collection year |
| Mileage outlier removal | Extreme mileage (e.g. 1M+ miles) is clearly erroneous | IQR filtering, separately for NEW and USED |
| Price outlier removal | Sub-£200 and hyper-premium outliers distort distributions | IQR filtering, separately for NEW and USED |

The UK registration code system encodes the half-year of registration (e.g., `21` = March 2021, `71` = September 2021). Validating and exploiting this domain knowledge allowed imputation of missing registration years without introducing guesswork — a clean example of domain knowledge improving data quality.

After cleaning: **360,915 usable listings** — price range £200–£70,349, mileage 0–128,300 miles, years 2006–2021.

The 3×3 panel below shows the cleaned distributions split by vehicle condition (combined, USED, NEW). The condition split reveals a structural break: NEW vehicles occupy a higher, tighter price band while USED vehicles span a much wider range.

![Price, mileage and year distributions by vehicle condition](images/distributions_overview.png)

---

#### Feature Engineering: Giving the Model Better Inputs

Raw features were transformed and new ones derived to improve model signal:

**Numerical transforms:** Price is right-skewed — log transformation normalises it for modelling. Mileage has a similar issue; cube-root transformation was tested against log and chosen because it better preserves the near-zero region (new cars with very low mileage). Vehicle age (derived from registration year) was log-transformed to compress the long tail of older vehicles.

**Derived features:**
- `vehicle_age` — more interpretable and directly useful than raw registration year
- `luxury_flag` — hand-classified from manufacturer names using domain knowledge; BMW, Mercedes-Benz, Audi, Porsche, Jaguar, Land Rover, and others classified as luxury
- `eco_flag` — boolean for electric, hybrid, and plug-in hybrid fuel types
- `vehicle_class` — Premium, Family/Utility, Commercial; derived from body type groupings

**How much do transforms help?**

| Feature | Raw correlation with price | After transform | Improvement |
|---|---|---|---|
| Vehicle age | −0.63 | −0.68 (log) | +0.05 |
| Mileage | −0.54 | −0.62 (cube root) | +0.08 |

The log and power transforms capture the non-linear depreciation curve — the relationship between price and these variables is curved, not straight, so transforming them to be more linear unlocks significant additional correlation.

---

#### What the Data Shows: Key Relationships

**The depreciation curve — age vs price**

![Age and mileage vs price: transformation comparison](images/age_vs_price_transforms.png)

Vehicle age has the strongest single relationship with price (r = −0.68 after log transform). The scatter plots across different transformations show clearly why the log transform wins: the raw age variable shows a curved relationship with price, while `age_log` linearises it substantially. Each year of age does not depreciate a car equally — the steepest drops happen in the first 1–3 years.

**Usage as a price signal — mileage vs price**

![Mileage vs price transformation comparison](images/mileage_vs_price_transforms.png)

Mileage carries a moderate negative correlation with price (r = −0.62 cube root-transformed). Importantly, mileage and age are correlated but *not the same signal* — a 5-year-old car with 10,000 miles is priced very differently from a 5-year-old car with 80,000 miles. Both features were retained in the final model for precisely this reason.

**The luxury premium**

![Price distribution by luxury status](images/luxury_price_violin.png)

Classifying manufacturers as luxury vs non-luxury reveals a striking price gap:

- **Luxury brands:** mean price £19,482
- **Non-luxury brands:** mean price £11,637
- **Premium:** £7,845 — a **67% uplift** for luxury

![Luxury vs non-luxury prices across body types](images/luxury_vs_nonluxury_by_body.png)

Crucially, the luxury premium persists *across all body types*. A luxury SUV commands more than a non-luxury SUV; a luxury hatchback commands more than a non-luxury hatchback. This is not a body type effect masquerading as a luxury effect — the premium is structural and consistent.

**Vehicle class hierarchy**

![Price distribution by vehicle class](images/class_price_violin.png)

Grouping body types into Commercial, Family/Utility, and Premium tiers shows the clearest categorical price separation in the dataset. Commercial and Premium vehicles both sit above Family/Utility, but for entirely different reasons — commercial vehicles (vans, pickups) command high prices due to utility, while Premium vehicles (coupes, convertibles) command premiums due to desirability.

**Fuel type and eco premium**

Eco-flagged vehicles (hybrids and electric) command a significant premium:
- **Eco = True:** mean price £22,911
- **Eco = False:** mean price £13,707
- **Premium:** £9,204 (+67%)

However, this is substantially a *confound* — eco vehicles tend to be newer and more likely to be luxury brands, so the fuel type signal is largely redundant once age and make are in the model. This was confirmed in the feature elimination stage.

![Eco flag and luxury flag cross-tabulation](images/eco_luxury_heatmap.png)

The cross-tab confirms the confound: eco vehicles are disproportionately luxury. The heatmap makes it clear that eco and luxury are not independent dimensions in this dataset.

**Mean price by body type**

![Mean price by body type](images/price_by_body_type.png)

SUVs, saloons, and coupes command the highest mean prices among standard body types. Hatchbacks — the most common type in the dataset — sit at the lower end despite their popularity. MPVs trail, reflecting their practical rather than premium positioning.

**The correlation heatmap**

![Numeric feature correlation matrix](images/correlation_heatmap.png)

The full correlation matrix confirms the hierarchy: age and mileage are the strongest numeric correlates with price. They are also correlated with each other (older cars have higher mileage) — but multicollinearity here is manageable because both carry independent information once the other is controlled for, as the model results confirm.

---

## From Data to Predictions

### Notebook 2 — Initial Machine Learning (`Initial_Machine_Learning.ipynb`)

Armed with a clean dataset and clear hypotheses from the EDA, three model families were trained and tuned. The notebook is fully self-contained: it runs its own cleaning and feature engineering pipeline from the raw CSV.

**Modelling pipeline:**
- Train / validation / test split (stratified)
- **Target encoding** applied to the high-cardinality `make_model` feature — encoded on training data only to prevent leakage
- MinMaxScaler on `age_log` and `mileage_cbrt`
- GridSearchCV with 5-fold CV for hyperparameter optimisation

#### Results: First Pass

| Model | Train R² | Test R² | Test MAE | Notes |
|---|---|---|---|---|
| **Decision Tree (tuned)** | 0.955 | **0.939** | 0.022 | Generalised well |
| KNN (n=5) | 0.925 | 0.885 | 0.030 | Strong local-structure capture |
| Linear Regression | 0.811 | 0.812 | 0.040 | Underfits — price is non-linear |

All metrics on log-transformed price. A Decision Tree MAE of 0.022 in log space corresponds to predictions within approximately **2–3% of actual price** once back-transformed — strong performance for a single tuned tree.

The best Decision Tree hyperparameters found by GridSearchCV: `max_depth=17`, `min_samples_leaf=4`, `min_samples_split=19`. The 5-fold cross-validation R² was **0.937 ± 0.001** — tight variance confirming stable generalisation across folds.

Linear Regression's near-zero gap between train and test R² (~0.811 both) confirms underfitting, not overfitting. The problem is inherently non-linear; no amount of data will make Linear Regression competitive here.

---

#### The Feature Elimination Story: Separating Signal from Noise

With the initial model performing well, the next question was: *which features are actually doing the work?*

Decision Tree feature importances from the first model:

| Feature | Importance | % of Total |
|---|---|---|
| `make_model_encoded` | 0.524 | **52.4%** |
| `age_log` | 0.254 | **25.4%** |
| `condition_USED` | 0.150 | **15.0%** |
| `mileage_cbrt` | 0.025 | 2.5% |
| `body_type_SUV` | 0.008 | 0.8% |
| All colour features combined | < 0.001 | ~0% |

**Three features (make_model, age, condition) account for 93% of the model's decision-making.**

**Iteration 1 → Remove colour features**

All six colour one-hot columns (Black, White, Grey, Blue, Silver, Red) carried feature importance of effectively zero. Removing them caused a Test R² drop of just **0.004** (0.939 → 0.935). The conclusion is unambiguous: car colour does not predict price in any meaningful way once you control for what the car is and how old it is. A black BMW is not worth more than a white one.

**Iteration 2 → Remove fuel type features**

After colour removal, fuel type features showed marginal and inconsistent importance across models. More importantly, the EDA had already flagged that fuel type is confounded with luxury status and vehicle age. Removing all fuel type one-hot columns reduced Test R² by a further **0.005** (0.935 → 0.930). The model sheds complexity with minimal cost.

**What remained — the core four predictors:**

| Feature | Role |
|---|---|
| `make_model_encoded` | Brand + model premium (52% of importance) |
| `age_log` | Depreciation curve (25% of importance) |
| `condition_USED` | New vs used pricing cliff (15% of importance) |
| `mileage_cbrt` | Usage proxy — independent signal to age |

These four features tell the complete story: **what is it, how old is it, has it been used, and how much?** The model confirms what any experienced car buyer already knows intuitively — colour and fuel type are secondary considerations at best. The make, the age, and the mileage are what set the price.

---

## Advanced Techniques

### Notebook 3 — Advanced Machine Learning (`Advanced Machine Learning.ipynb`)

#### Part 1: Pushing Predictive Performance

**Feature selection benchmarked against ensemble baselines:**

| Method | R² | MAE |
|---|---|---|
| **RF + SelectKBest** | **0.939** | **0.021** |
| RF + RFE | 0.937 | 0.021 |
| Sequential Forward Selection (k=5) | 0.935 | 0.021 |
| Random Forest (full features) | 0.922 | 0.023 |
| HistGradientBoosting (full features) | 0.920 | 0.023 |

Random Forest combined with SelectKBest (f_regression scoring) matched the tuned Decision Tree from Notebook 2 — both at **R² = 0.939**. This is not a coincidence: SelectKBest identifies the features most linearly correlated with price (age, mileage, make_model), which are precisely the features the Decision Tree feature importance analysis also identified. Two independent methodologies converging on the same answer is strong validation.

Sequential Forward Selection independently confirmed the feature hierarchy:
- k=1: `age_log` alone gets R² = 0.481
- k=2: add `make_model_encoded` → R² = 0.929
- k=3: add `mileage_cbrt` → R² = 0.927
- k=4+: diminishing returns from fuel type and body type

Ensemble-of-ensembles (StackingRegressor, VotingRegressor) were also evaluated — combining base models via a meta-learner and average/weighted voting strategies.

---

#### What SHAP Tells Us: Understanding the Model's Decisions

SHAP (SHapley Additive exPlanations) values were computed using `TreeExplainer` to explain *why* the model makes specific predictions — not just which features matter overall.

**Global feature importance confirmed the hierarchy:**
- `make_model_encoded` → highest magnitude SHAP values; luxury makes cause the largest upward pushes
- `age_log` → consistent negative SHAP contribution as age increases; the depreciation signal is highly reliable
- `mileage_cbrt` → negative SHAP, but with more variance — high-mileage cars in good condition can defy the trend
- `condition_USED` → large one-time downward push when condition = USED

**The luxury interaction — SHAP's most important finding:**

SHAP interaction analysis between `make_model_encoded` and `age_log` revealed that **luxury cars depreciate differently from economy cars**. For a standard economy hatchback, each additional year of age produces a steep SHAP-value drop. For a luxury sports car or premium SUV, the slope is noticeably shallower — luxury brands hold value better over time. This non-linear interaction is invisible to Linear Regression but captured naturally by tree-based models, which is the fundamental reason linear approaches underperform here.

**Price-segment-dependent importance:**

SHAP analysis revealed that feature importance is not uniform across the price distribution:
- **Budget cars (< £10k):** Mileage and condition are the dominant signals
- **Mid-market (£10–20k):** Age and make become equally important
- **Premium (> £20k):** Make/model drives 70%+ of the prediction — brand identity dominates at the top of the market

---

#### Part 2: What Doesn't Work, and Why

Testing techniques that didn't improve performance is as valuable as finding those that do.

**Dimensionality Reduction:**

| Technique | R² | Notes |
|---|---|---|
| Baseline Linear Regression | 0.813 | Full engineered feature set |
| PCA → Linear Regression | 0.625 | −0.188 — significant information loss |
| Isomap → Linear Regression | 0.116 | Non-linear manifold incompatible with LR |

PCA compresses the feature space into components that maximise variance — but the variance relevant to price prediction is not the same as total variance. The features most important for price (age, make, mileage) share variance with features that carry less price signal, and PCA cannot distinguish between them. t-SNE and MDS were also evaluated using the trustworthiness metric (n_neighbors=10) for neighbourhood preservation quality.

**The lesson:** the hand-engineered feature set from the EDA phase is already a near-optimal representation of the signal. Dimensionality reduction adds complexity without adding predictive power.

**Clustering as Feature Engineering:**

| Model | R² | Notes |
|---|---|---|
| HGB alone | 0.910 | Baseline |
| HGB + K-Means clusters | 0.910 | No change |
| HGB + Agglomerative clusters | 0.910 | No change |
| HGB + DBSCAN clusters | 0.909 | Marginal negative |

K-Means, Agglomerative, and DBSCAN cluster assignments were added as additional features. The result was flat — zero lift. Tree-based models already discover the implicit price groupings through their split structure; appending a cluster label is redundant. This is a useful negative result: it confirms that the existing features are sufficient and that the tree architecture is already learning any latent segment structure.

**Polynomial Regression:**

| Model | R² | MAE |
|---|---|---|
| Polynomial features (degree 2) | 0.850 | 0.033 |
| Polynomial features (degree 3) | 0.849 | 0.032 |
| Bayesian Ridge | 0.813 | 0.037 |
| Linear baseline | 0.813 | 0.037 |

Degree-2 polynomial features give a meaningful R² lift of +0.037 over the linear baseline, confirming quadratic relationships in the data. Degree 3 provides no additional gain — the non-linearity goes beyond simple polynomial terms, which is precisely why tree-based models are the right tool for this problem.

---

## Results Summary

| Model | Test R² | Test MAE | Notebook |
|---|---|---|---|
| **Decision Tree (tuned)** | **0.939** | 0.022 | 2 |
| **RF + SelectKBest** | **0.939** | 0.021 | 3 |
| Random Forest (baseline) | 0.922 | 0.023 | 3 |
| HistGradientBoosting | 0.920 | 0.023 | 3 |
| KNN (n=5) | 0.885 | 0.030 | 2 |
| Polynomial (degree 2) | 0.850 | 0.033 | 3 |
| Linear Regression | 0.812 | 0.040 | 2 |
| PCA → Linear Regression | 0.625 | 0.054 | 3 |

> All metrics on log-transformed price. R² = 0.939 corresponds to predictions within approximately **2–3% of actual price** on back-transformation — strong performance given the breadth of makes, models, and conditions in the dataset.

**Top-level conclusions:**
- Tree-based models decisively outperform linear methods — this is a non-linear problem
- The core signal lives in three features: **make/model, age, and mileage**
- Colour and fuel type contribute negligible signal once make and age are controlled for
- SHAP reveals luxury brands depreciate more slowly — a non-linear interaction invisible to linear models
- Dimensionality reduction and clustering add no value — the engineered features are already optimal
- Two independent methods (Decision Tree feature elimination + Sequential Forward Selection) converge on the same top-3 feature set, providing strong cross-validation of the finding

---

## Technologies

| | |
|---|---|
| **Language** | Python 3.12 |
| **Data manipulation** | pandas, NumPy |
| **Visualisation** | matplotlib, seaborn |
| **Machine learning** | scikit-learn |
| **Interpretability** | SHAP |
| **Tree visualisation** | dtreeviz |
| **Environment** | Jupyter Notebook |
