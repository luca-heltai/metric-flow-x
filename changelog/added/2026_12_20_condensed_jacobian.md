- Add `Condense cell unknowns` (PETSc backend with MUMPS, direct solver only):
  the IDA Newton systems are solved by eliminating each cell's area and velocity
  unknowns with a small dense LU and factorizing only the remaining trace and
  terminal-pressure system with MUMPS. Solutions match the full MUMPS solve to
  round-off; later Jacobians reuse the reduced sparsity pattern and with it the
  MUMPS analysis. A Jacobian with a singular cell block falls back to the full
  matrix. On the 200k-vessel network (10 ms, 16 ranks) the run time drops from
  23.7 s to 14.9 s. Default `false`.
