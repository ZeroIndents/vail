import os

# Tiny models: OpenMP thread spin-up costs more than the work itself.
os.environ.setdefault("OMP_NUM_THREADS", "1")
