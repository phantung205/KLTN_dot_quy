import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, precision_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from configs import csv_cfg
from src.csv import data_preprocessing


# preprocessing and standardization
def build_preprocessor():
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    binary_transformer = SimpleImputer(
        strategy="most_frequent"
    )

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, csv_cfg.numeric_features),
            ("bin", binary_transformer, csv_cfg.binary_features),
            ("cat", categorical_transformer, csv_cfg.categorical_features)
        ],
        sparse_threshold=0.0
    )

    return preprocessor


# build candidate models
def build_candidates(y_train):
    # positive and negative sample ratio
    negative = (y_train == 0).sum()
    positive = (y_train == 1).sum()
    scale_pos_weight = negative / positive

    candidates = {
        # Gaussian Naive Bayes
        "GaussianNB": GaussianNB(),

        # Logistic Regression
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=csv_cfg.random_state
        ),

        # Random Forest
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=csv_cfg.random_state,
            n_jobs=-1
        ),

        # XGBoost
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=csv_cfg.random_state,
            n_jobs=-1
        ),

        # LightGBM
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=csv_cfg.random_state,
            n_jobs=-1,
            verbosity=-1
        )
    }

    return candidates



# cross-validation evaluation
def evaluate_models():
    # load data using train
    x_train, _, y_train, _ = (data_preprocessing.preprocess_and_split())

    # Build preprocessing
    preprocessor = build_preprocessor()

    # Build models
    candidates = build_candidates(y_train)

    # Repeated Stratified K-Fold
    cv = RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=csv_cfg.random_state)

    # Evaluation metrics
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "recall": "recall",
        "precision": make_scorer(precision_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }

    results = []
    print("===== start validation cross =====")
    for name, clf in candidates.items():
        print(f"Evaluating model : {name}")

        # Pipeline: preprocessing + model
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("clf", clf)
        ])

        # Cross-validation
        res = cross_validate(
            estimator=pipeline,
            X=x_train,
            y=y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
            error_score="raise"
        )

        # Collect results
        results.append({
            "Model": name,
            "ROC AUC": res["test_roc_auc"].mean(),
            "ROC AUC std": res["test_roc_auc"].std(),
            "PR AUC": res["test_pr_auc"].mean(),
            "PR AUC std": res["test_pr_auc"].std(),
            "Recall": res["test_recall"].mean(),
            "Recall std": res["test_recall"].std(),
            "Precision": res["test_precision"].mean(),
            "F1": res["test_f1"].mean()
        })

    # Convert to DataFrame
    results_df = pd.DataFrame(results)

    # Sort by PR AUC, then Recall
    results_df = results_df.sort_values(
        by=["PR AUC", "Recall"],
        ascending=False
    )

    print("===== cross-validation results =====")
    print(results_df.round(4).to_string(index=False))
    return results_df


if __name__ == "__main__":
    evaluate_models()
