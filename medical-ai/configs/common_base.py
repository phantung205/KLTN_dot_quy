import os

#----------------------
# directory root project
#----------------------
root_project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


#----------------------
# directory data
#----------------------
dir_data = os.path.join(root_project,"data")
dir_data_raw = os.path.join(dir_data,"raw")
dir_data_processed = os.path.join(dir_data,"processed")

# directory data download for hungging face
dir_data_download = os.path.join(dir_data_raw,"brain_stroke_ct")


#----------------------
# directory reports
#----------------------
dir_reports = os.path.join(root_project,"reports")


#----------------------
# directory trained_models
#----------------------
dir_trained_models = os.path.join(root_project,"trained_models")



