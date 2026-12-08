from lazypredict.Supervised import LazyClassifier
from sklearn.metrics import recall_score
from sklearn.model_selection import  train_test_split
from configs import csv_cfg
from src.csv import data_preprocessing

# random state
rs = csv_cfg.random_state

# load data train , test
x_train, x_test, y_train, y_test = data_preprocessing.preprocess_and_split()

# Separate validation from training, because the test is only for evaluation
x_tr, x_val, y_tr, y_val = train_test_split(x_train, y_train,test_size=0.2,stratify=y_train,random_state=rs)


#---------------------------------------------------------
#STEP 1: Quick survey of models
#---------------------------------------------------------
# Because LazyPredict's built-in "recall" function is a 2-weighted average recall.
# Rebuild the recall function to evaluate the recall for class 1.
def recall_stroke(y_true, y_pred):
    return recall_score(y_true, y_pred, pos_label=1, zero_division=0)

# initialization LazyClassifier
clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=recall_stroke)
# fit data
models, predictions = clf.fit(x_tr, x_val, y_tr, y_val)


# Extract the three columns and sort them by ROC and AUC.
cols = ["ROC AUC", "recall_stroke", "Balanced Accuracy"]
print("===== sắp sếp theo ROC AUC =====")
print(models.sort_values(by="ROC AUC", ascending=False)[cols].head(10))


# #---------------------------------------------------------
# # STEP 2: Carefully evaluate several selected models from LazyClassifier using cross-validation.
# #---------------------------------------------------------
# def build_preprocessor():
#     numeric = Pipeline([
#         ("imputer", SimpleImputer(strategy="median")),
#         ("scaler", StandardScaler()),
#     ])
#     binary = SimpleImputer(strategy="most_frequent")
#     categorical = Pipeline([
#         ("imputer", SimpleImputer(strategy="most_frequent")),
#         ("onehot", OneHotEncoder(handle_unknown="ignore")),
#     ])
#     return ColumnTransformer([
#         ("num", numeric, csv_cfg.numeric_features),
#         ("bin", binary, csv_cfg.binary_features),
#         ("cat", categorical, csv_cfg.categorical_features),
#     ])
#
#
#
# candidates = {
#     # mốc so sánh: chỉ dùng mỗi tuổi
#     "Baseline chỉ tuổi": Pipeline([
#         ("pre", ColumnTransformer([("age", StandardScaler(), ["age"])])),
#         ("clf", LogisticRegression(class_weight="balanced")),
#     ]),
#     "Logistic Regression": Pipeline([
#         ("pre", build_preprocessor()),
#         ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
#     ]),
#     "Random Forest": Pipeline([
#         ("pre", build_preprocessor()),
#         ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
#                                        class_weight="balanced_subsample",
#                                        n_jobs=-1, random_state=rs)),
#     ]),
#     "HistGradientBoosting": Pipeline([
#         ("pre", build_preprocessor()),
#         ("clf", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
#                                                max_iter=200, class_weight="balanced",
#                                                random_state=rs)),
#     ]),
# }
#
# cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=rs)
# scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "recall": "recall"}
#
# rows = []
# for name, model in candidates.items():
#     res = cross_validate(model, x_train, y_train, cv=cv, scoring=scoring)
#     rows.append({
#         "Model": name,
#         "ROC AUC": res["test_roc_auc"].mean(),
#         "ROC AUC (std)": res["test_roc_auc"].std(),
#         "PR AUC": res["test_pr_auc"].mean(),
#         "Recall": res["test_recall"].mean(),
#     })
#
# print("\n===== Cross-validation trên tập train =====")
# print(pd.DataFrame(rows).sort_values("ROC AUC", ascending=False).round(3).to_string(index=False))