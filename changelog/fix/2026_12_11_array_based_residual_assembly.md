- Speed up residual assembly about 5x on the 200k-vessel network (16 ranks: 11.1 s to
  2.0 s for 129 residuals). Vector entries are read and written through the local PETSc
  arrays (`local_vector_access.h`) instead of one PETSc call per entry. Vessel
  properties come from dense tables instead of `std::map` lookups. The cell loop uses
  tabulated reference shape data and straight-segment geometry instead of `FEValues`.
  Junctions and boundaries take cell end values from tables and compute each area
  flux once. Boundary faces resolve their closure and terminal data once per setup.
  Residuals agree with the previous code to round-off.
