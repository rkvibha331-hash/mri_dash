"""Download the Kaggle brain tumour MRI dataset, then train and evaluate."""
import subprocess, sys
from pathlib import Path
import kagglehub
from core import CLASSES

root = Path(kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset"))
data = next((p.parent for p in root.rglob("Training") if (p.parent / "Testing").is_dir()), None)
if data is None:
    sys.exit(f"Training/ and Testing/ not found under {root}")
for split in ("Training", "Testing"):
    for c in CLASSES:
        n = len(list((data / split / c).glob("*")))
        if n == 0: sys.exit(f"No images in {data / split / c}. Check the folder names.")
        print(split, c, n)
subprocess.run([sys.executable, "train.py", "--data", str(data)], check=True)
