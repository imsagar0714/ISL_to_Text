$ErrorActionPreference = "Stop"
.\.venv\Scripts\python.exe -m backend.model.train --epochs 6 --batch-size 32 --samples-per-class 12

