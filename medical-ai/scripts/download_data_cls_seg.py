from huggingface_hub import snapshot_download
from configs import common_base



local_dir = snapshot_download(
    repo_id="Karrar-Alhdrawi/brain-stroke-ct-dataset",
    repo_type="dataset",
    local_dir=common_base.dir_data_download,
)
print("Đã tải xong tại:", local_dir)