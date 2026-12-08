from configs import csv_cfg
import os
import pandas as pd
from ydata_profiling import ProfileReport


def generate_classifier_report():
    dir_report = csv_cfg.dir_reports_csv
    file_name = csv_cfg.file_name_report

    # create the folder if it doesn't already exist
    os.makedirs(dir_report,exist_ok=True)

    # read data
    df = pd.read_csv(csv_cfg.path_data_raw_csv)

    # create report
    profile = ProfileReport(df,title=file_name,explorative=True)

    # full path to save report the report
    path_report = os.path.join(dir_report,file_name)

    # ghi đè file nếu đã tồn tại
    profile.to_file(path_report)

    print(f" Report created at: {path_report}")


if __name__ == '__main__':
    generate_classifier_report()