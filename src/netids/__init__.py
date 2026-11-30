"""Network intrusion detection on UNSW-NB15 flow records."""

import os

# At most two threads (shared laptop). Must be set before NumPy / scikit-learn load.
N_THREADS = 2
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = str(N_THREADS)
