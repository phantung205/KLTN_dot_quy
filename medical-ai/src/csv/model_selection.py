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

