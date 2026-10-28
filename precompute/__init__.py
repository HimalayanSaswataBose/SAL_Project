import os

# The login node gives the whole user session one CPU core; BLAS libraries that start a
# thread per visible core (20) thrash under that quota (a 257x80 matmul went 1 ms -> 220 ms).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
