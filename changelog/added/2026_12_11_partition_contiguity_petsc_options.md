- Add `Partition contiguous parts` to disable METIS's contiguous-part constraint, which
  can leave large trees badly balanced, and `PETSc options` to pass PETSc options
  database entries (for example `-mat_mumps_icntl_20 0`) from the input file.
