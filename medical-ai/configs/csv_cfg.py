import os
from configs import common_base


#-------------------------
# data
#-------------------------
dir_data_raw_csv = os.path.join(common_base.dir_data_raw,"csv")
dir_data_processed_csv = os.path.join(common_base.dir_data_processed,"csv")

path_data_raw_csv = os.path.join(dir_data_raw_csv,"stroke_dataset.csv")


#-------------------------
# reports
#-------------------------
dir_reports_csv = os.path.join(common_base.dir_reports,"csv")


# directory parameter optimal
dir_parameter_optimal = os.path.join(dir_reports_csv,"parameter_optimal")


# directory statistic data
dir_csv_eda = os.path.join(dir_reports_csv,"eda")
file_name_report = "report_clinical.html"


#-------------------------
# models
#-------------------------
dir_models_csv = os.path.join(common_base.dir_trained_models,"csv")


#-------------------------
# columns
#-------------------------
target_col = ["stroke"]
numeric_features = [
    "age",
    "bmi",
    "sleep_duration_hours",
    "bed_sin",
    "bed_cos",
]
binary_features = [
    "hypertension",
    "high_cholesterol",
    "congestive_heart_failure",
    "coronary_heart_disease",
    "angina",
    "heart_attack",
    "kidney_disease",
]
categorical_features = [
    "smoking_status",
    "diabetes",
]
drop_cols = [
    "SEQN", "race", "weight_kg", "height_cm", "bmi_category","cancer","liver_condition",
    "employment_status", "education", "marital_status", "sleep_bedtime","thyroid_problem",
    "gender","alcohol_frequency",
]

#-------------------------
# train
#-------------------------
# test size và random-state
test_size = 0.1
random_state = 42