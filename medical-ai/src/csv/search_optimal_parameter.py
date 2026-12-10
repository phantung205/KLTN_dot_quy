import argparse
import os
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from configs import csv_cfg
from src.csv import data_preprocessing
from sklearn.naive_bayes import GaussianNB



def get_args():
    parser = argparse.ArgumentParser(description="best parameter")
    parser.add_argument("--random_state","-r",type=int,default=csv_cfg.random_state, help="random state")
    parser.add_argument("--model_name","-m",type=str,default="gaussian_nb", help="choice model")
    args = parser.parse_args()
    return args


def parameter(args, scale_pos_weight):
    if args.model_name == "random_forest":
        clf = RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=args.random_state,
            n_jobs=1,
        )
        param_grid = {
            "classifier__n_estimators": [200, 400, 600, 800],
            "classifier__max_depth": [None, 5, 10, 20],
            "classifier__min_samples_split": [2, 5, 10, 20],
            "classifier__min_samples_leaf": [2, 4, 8, 12],
            "classifier__max_features": ["sqrt", 0.5, 0.8],
            "classifier__criterion": ["gini", "entropy"],
        }

    elif args.model_name == "logistic":
        clf = LogisticRegression(
            class_weight="balanced",
            random_state=args.random_state,
        )
        param_grid = {
            "classifier__C": [0.001, 0.01, 0.1, 1, 10, 100],
            "classifier__solver": ["lbfgs"],
            "classifier__max_iter": [2000],
        }

    elif args.model_name == "xgboost":
        clf = XGBClassifier(
            eval_metric="logloss",
            random_state=args.random_state,
            n_jobs=1,
        )
        param_grid = {
            "classifier__n_estimators": [200, 400],
            "classifier__learning_rate": [0.03, 0.1],
            "classifier__max_depth": [2, 4],
            "classifier__min_child_weight": [1, 5],
            "classifier__subsample": [0.8, 1.0],
            "classifier__colsample_bytree": [0.8, 1.0],
            "classifier__gamma": [0, 0.2],
            "classifier__reg_lambda": [1, 5],
            "classifier__scale_pos_weight": [
                scale_pos_weight * 0.75,
                scale_pos_weight * 1.25,
            ],
        }

    elif args.model_name == "lightgbm":
        clf = LGBMClassifier(
            class_weight="balanced",
            random_state=args.random_state,
            n_jobs=1,
            verbosity=-1,
        )
        param_grid = {
            "classifier__n_estimators": [200, 400, 600],
            "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "classifier__max_depth": [-1, 3, 5, 7],
            "classifier__num_leaves": [7, 15, 31],
            "classifier__min_child_samples": [10, 20, 40],
            "classifier__reg_lambda": [0, 1, 5, 10],
        }

    elif args.model_name == "gaussian_nb":
        clf = GaussianNB()
        param_grid = {
            "classifier__var_smoothing": [
                1e-12, 1e-11, 1e-10, 1e-9,
                1e-8, 1e-7, 1e-6, 1e-5,
            ],
        }

    else:
        raise ValueError(
            "model_name phải là random_forest, logistic, xgboost hoặc lightgbm"
        )

    return clf, param_grid

def main():
    args = get_args()
    x_train, _, y_train, _ = data_preprocessing.preprocess_and_split(
        random_state=args.random_state
    )

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num_feature", numeric_transformer, csv_cfg.numeric_features),
        ("cat_feature", categorical_transformer, csv_cfg.categorical_features),
        ("binary", SimpleImputer(strategy="most_frequent"), csv_cfg.binary_features),
    ])

    positive_count = (y_train == 1).sum()
    negative_count = (y_train == 0).sum()
    if positive_count == 0:
        raise ValueError("Training data contains no positive (class 1) examples.")
    scale_pos_weight = negative_count / positive_count

    model, param_grid = parameter(args, scale_pos_weight)
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.random_state)

    scoring = {
        "precision_1": make_scorer(
            precision_score, pos_label=1, zero_division=0
        ),
        "recall_1": make_scorer(
            recall_score, pos_label=1, zero_division=0
        ),
        "f1_1": make_scorer(
            f1_score, pos_label=1, zero_division=0
        ),
    }


    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        refit="recall_1",
        n_jobs=-1,
        verbose=2,
    )
    grid_search.fit(x_train, y_train)

    best_params = grid_search.best_params_
    best_index = grid_search.best_index_
    cv_results = grid_search.cv_results_
    best_precision = cv_results["mean_test_precision_1"][best_index]
    best_recall = cv_results["mean_test_recall_1"][best_index]
    best_f1 = cv_results["mean_test_f1_1"][best_index]
    print("Best Params:")
    print(best_params)
    print(f"CV Precision (class 1): {best_precision:.4f}")
    print(f"CV Recall (class 1):    {best_recall:.4f}")
    print(f"CV F1 (class 1):        {best_f1:.4f}")

    # save parameter
    os.makedirs(csv_cfg.dir_parameter_optimal, exist_ok=True)
    save_path = os.path.join(csv_cfg.dir_parameter_optimal, f"best_params_{args.model_name}.txt")

    # ghi file
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("Best Parameters:\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")
        f.write(f"\nCV Precision (class 1): {best_precision:.4f}\n")
        f.write(f"CV Recall (class 1): {best_recall:.4f}\n")
        f.write(f"CV F1 (class 1): {best_f1:.4f}\n")

    print(f"Saved best parameters to: {save_path}")

if __name__ == "__main__":
    main()
