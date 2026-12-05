# Insurance Recommender Model

A university project (2024): a recommendation system that suggests insurance products to clients, based on their profile, the policies they already hold, and their claims history.

## What we did

- **Data cleaning and preparation:** merged and cleaned several related tables: life and health policies, pension, home and car insurance, claims, and client demographics. Handled missing values, inconsistent formats and categorical encoding.
- **Exploratory analysis:** correlations, chi-square tests and ANOVA between client attributes and the products they hold, with visualizations for every table (see the notebooks in `data_clean/`).
- **Client segmentation:** K-Means clustering, evaluated with silhouette score.
- **Product associations:** association-rule mining (Apriori) to find which products tend to be held together.
- **Supervised prediction:** Random Forest and XGBoost classifiers that predict which product fits a client, evaluated with accuracy and weighted F1.
- **Collaborative filtering:** a recommender built with the Surprise library, evaluated with RMSE, precision and recall.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Surprise · mlxtend · SciPy · statsmodels · matplotlib · seaborn · Jupyter

## Repository structure

| Folder | Contents |
|---|---|
| `data_clean/` | Cleaning and analysis notebooks, one per table, plus the model scripts |
| `data_clean/common/` | Shared helper functions |
| `plots/` | Saved figures |
| `referance_code/` | Reference code from course exercises |

## About the data

The dataset is confidential and is **not included** in this repository. The notebooks keep their charts, so the analysis can be followed without it. The code expects the CSV files in a `data/` folder, so it will not run without them.

## Team

- [Jenia Bartal](https://github.com/jeniabartal)
- [wing2005](https://github.com/wing2005)
