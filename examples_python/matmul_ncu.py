"""

   Minimal matmul for profiling the effect of the thread mapping and tiling
    
   Description:
      Launches one kernel one time (after a warm-up launch that triggers the JIT compilation),     
      so the Nsight Compute report contains only what we want to look at.

   Usage:
      python matmul_ncu.py good # col, row = cuda.grid(2)
      python matmul_ncu.py bad  # row, col = cuda.grid(2)

   Profile with (see also profile_matmul_ncu.sh):
      ncu --kernel-name regex:matmul --launch-skip 1 --launch-count 1 \
          --metrics <metrics> python matmul_ncu.py good 32

      good   mapping strategy (bad, good, or tiled)
      32     block size in y direction

   Author:
      Luis Laguarda

"""
import statistics
import sys

import numpy as np
from numba import cuda, float32

N  = 1024                   # square matrices: C (N x N) = A (N x N) B (N x N)
BY = int(sys.argv[2]) if len(sys.argv) > 2 else 32
THREADS_UNTILED = (32, BY)  # blockDim = (x, y), as on the slides
WARMUP  = 5                 # launches before timing (JIT + GPU clock ramp-up)
REPEATS = 20                # timed launches
T = 32                      # tile size of the tiled kernel (blocks of T x T)

@cuda.jit
def matmul_good(A, B, C):
   col, row = cuda.grid(2) # x -> column: warp = one row
   if row < C.shape[0] and col < C.shape[1]:
      acc = float32(0.0)
      for k in range(A.shape[1]):
         acc += A[row, k] * B[k, col]
      C[row, col] = acc

@cuda.jit
def matmul_bad(A, B, C):
   row, col = cuda.grid(2) # x -> row: warp = one column
   if row < C.shape[0] and col < C.shape[1]:
      acc = float32(0.0)
      for k in range(A.shape[1]):
         acc += A[row, k] * B[k, col]
      C[row, col] = acc

@cuda.jit
def matmul_tiled(A, B, C):
   tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
   col = cuda.blockIdx.x * T + tx
   row = cuda.blockIdx.y * T + ty

   sh_A = cuda.shared.array((T, T), float32)
   sh_B = cuda.shared.array((T, T), float32)

   acc = float32(0.0)
   for m in range((A.shape[1] + T - 1) // T):      # phases along K
      k_A = m * T + tx                             # column of A to load
      k_B = m * T + ty                             # row of B to load
      sh_A[ty, tx] = (A[row, k_A]
                     if row < A.shape[0] and k_A < A.shape[1]
                     else float32(0.0))
      sh_B[ty, tx] = (B[k_B, col]
                     if k_B < B.shape[0] and col < B.shape[1]
                     else float32(0.0))
      cuda.syncthreads()                           # tiles loaded

      for k in range(T):
         acc += sh_A[ty, k] * sh_B[k, tx]
      cuda.syncthreads()                           # tiles used

   if row < C.shape[0] and col < C.shape[1]:
      C[row, col] = acc

def main():
   mapping = sys.argv[1] if len(sys.argv) > 1 else "good"

   kernel = {"good": matmul_good, "bad": matmul_bad, "tiled": matmul_tiled}[mapping]
   threads = (T, T) if mapping == "tiled" else THREADS_UNTILED

   rng = np.random.default_rng(42)
   A = cuda.to_device(rng.random((N, N), dtype=np.float32))
   B = cuda.to_device(rng.random((N, N), dtype=np.float32))
   C = cuda.device_array((N, N), dtype=np.float32)

   blocks = ((N + threads[0] - 1) // threads[0],
             (N + threads[1] - 1) // threads[1])

   # jit compile + clock ramp-up
   for _ in range(WARMUP):              
      kernel[blocks, threads](A, B, C)

   # timing with cuda events
   start, end = cuda.event(), cuda.event()
   times = []
   for _ in range(REPEATS):
      start.record()
      kernel[blocks, threads](A, B, C)
      end.record()
      end.synchronize()
      times.append(cuda.event_elapsed_time(start, end)) # important: ms!

   ms = statistics.median(times)
   tflops = 2 * N**3 / (ms * 1e-3) / 1e12
   print(f"{mapping:5s} mapping: {ms:.3f} ms (median of {REPEATS},"
         f" min {min(times):.3f}, max {max(times):.3f}),"
         f" {tflops:.2f} TFLOP/s")
   
   # correctness check against NumPy
   ref = A.copy_to_host() @ B.copy_to_host()
   assert np.allclose(C.copy_to_host(), ref, rtol=1e-3, atol=1e-3)

if __name__ == "__main__": main()
