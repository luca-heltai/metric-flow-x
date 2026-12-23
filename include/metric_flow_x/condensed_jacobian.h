#ifndef metric_flow_x_condensed_jacobian_h
#define metric_flow_x_condensed_jacobian_h

#include <metric_flow_x/config.h>

#ifdef METRIC_FLOW_X_WITH_PETSC

#  include <deal.II/base/index_set.h>
#  include <deal.II/base/mpi_stub.h>

#  include <deal.II/dofs/dof_handler.h>

#  include <deal.II/lac/petsc_sparse_matrix.h>
#  include <deal.II/lac/petsc_vector.h>

#  include <petscksp.h>

#  include <metric_flow_x/junction_head_reduction.h>
#  include <metric_flow_x/local_jacobian_target.h>

#  include <array>
#  include <memory>
#  include <unordered_map>
#  include <vector>

namespace MetricFlowX
{
  /**
   * Direct solves with the Newton matrix after eliminating the cell unknowns.
   *
   * The unknowns split into cell unknowns c (components 0 and 1, the cell's
   * area and velocity) and reduced unknowns t (face traces, components 2 and
   * 3, and capacitor pressures, component 4). A cell row of the Jacobian
   * depends only on its own cell's c and on its own cell's traces, so J_cc is
   * block diagonal with one block per cell, and
   *
   *   S = J_tt - J_tc J_cc^{-1} J_ct,   S x_t = r_t - J_tc J_cc^{-1} r_c,
   *   x_c = J_cc^{-1} r_c - G x_t,      G = J_cc^{-1} J_ct (per cell),
   *
   * gives the exact solution of J x = r. The Jacobian entries are kept in
   * local storage: dense J_cc and J_ct per owned cell, and the rows of the
   * owned reduced DoFs in the fixed pattern of the full Jacobian. They are
   * filled either from an assembled matrix (setup(matrix)) or entry by entry
   * through the LocalJacobianTarget interface, between begin_assembly() and
   * setup(); setup() then condenses and factorizes S with MUMPS, and solve()
   * applies the inverse.
   *
   * The pattern of S is the union of the patterns seen so far. As long as a
   * new Jacobian fits into it, PETSc keeps the MUMPS analysis and only
   * refactorizes. MUMPS options use the prefix "mfx_condensed_". By default,
   * MUMPS chooses the analysis and ordering and uses dense right-hand sides.
   */
  template <int dim, int spacedim>
  class CondensedJacobian : public LocalJacobianTarget
  {
  public:
    using MatrixType = dealii::PETScWrappers::MPI::SparseMatrix;
    using VectorType = dealii::PETScWrappers::MPI::Vector;

    // The layout of the DoFs and the pattern of the reduced rows (from the
    // sparsity of `pattern`, typically the full Jacobian) are read once;
    // create a new object after the DoFs are redistributed.
    CondensedJacobian(
      const dealii::DoFHandler<dim, spacedim> &dof_handler,
      const dealii::IndexSet                  &owned_dofs,
      const dealii::IndexSet                  &relevant_dofs,
      const MatrixType                        &pattern,
      MPI_Comm                                 communicator,
      const std::vector<std::vector<std::pair<dealii::types::global_dof_index,
                                              dealii::types::global_dof_index>>>
        *junction_traces = nullptr);

    ~CondensedJacobian();

    CondensedJacobian(const CondensedJacobian &) = delete;
    CondensedJacobian &
    operator=(const CondensedJacobian &) = delete;

    /**
     * Condense the Jacobian J and factorize S. Returns false on all ranks if
     * a cell block is numerically singular; the object then cannot solve
     * until a later setup() succeeds.
     */
    bool
    setup(const MatrixType &jacobian);

    // Zero the local storage and reset the entry factor to one.
    void
    begin_assembly();

    // Condense and factorize the entries added since begin_assembly();
    // returns false on all ranks if a cell block is singular.
    bool
    setup();

    // LocalJacobianTarget: rows must be owned. A nonzero entry outside the
    // cell block structure or the reduced pattern is an error.
    void
    add(dealii::types::global_dof_index row,
        dealii::types::global_dof_index column,
        double                          value) override;

    // z = J^{-1} r for the Jacobian of the last successful setup().
    void
    solve(const VectorType &r, VectorType &z);

    dealii::types::global_dof_index
    n_reduced_dofs() const;

    // With `junction_traces`, the trace system is solved through one unknown
    // per junction (JunctionHeadReduction) as long as its structure allows;
    // otherwise, or after a setup the reduction rejects, with S itself.
    bool
    uses_junction_heads() const
    {
      return junction_heads != nullptr;
    }

    // Unknowns of the system factorized by MUMPS.
    dealii::types::global_dof_index
    n_factorized_dofs() const
    {
      return junction_heads ? junction_heads->n_junctions() : n_reduced;
    }

    // Number of times the pattern of S had to be (re)built, which repeats the
    // MUMPS analysis; the other setups only refactorize.
    unsigned int
    n_pattern_builds() const
    {
      return pattern_builds;
    }

  private:
    MPI_Comm communicator;

    // Cell unknowns per cell, 2 (p + 1), and traces per cell.
    unsigned int                  block_size = 0;
    static constexpr unsigned int n_traces   = 4;

    dealii::IndexSet owned_dofs;
    dealii::IndexSet relevant_dofs;

    // Owned cells: global cell unknowns [c * block_size + i], global traces
    // [c * n_traces + j], and the local reduced index of each trace.
    std::vector<dealii::types::global_dof_index> cell_dofs;
    std::vector<dealii::types::global_dof_index> trace_dofs;
    std::vector<unsigned int>                    trace_reduced_local;

    // Owned and ghost cells: cell unknown -> (cell slot, local index), and
    // the cell's traces [slot * n_traces + j].
    std::unordered_map<dealii::types::global_dof_index, unsigned int>
      relevant_cell_unknown; // construction only
    std::vector<dealii::types::global_dof_index> relevant_traces;

    // Owned reduced DoFs in ascending order; their reduced numbers are
    // reduced_begin + k. reduced_number holds the reduced number of every
    // owned and ghost reduced DoF (stored as double).
    std::vector<dealii::types::global_dof_index> owned_reduced;
    PetscInt                                     reduced_begin = 0;
    PetscInt                                     n_reduced     = 0;
    VectorType                                   reduced_number;

    // Per owned cell: J_cc (factorized in place to the LU of the row-scaled
    // block, with pivots and row scales) and J_ct (replaced in place by
    // G = J_cc^{-1} J_ct), both row major.
    std::vector<double> cell_block;
    std::vector<int>    pivots;
    std::vector<double> row_scale;
    std::vector<double> coupling;

    // Owned rows (contiguous): >= 0 is c * block_size + i for row i of owned
    // cell c, < 0 is -(k + 1) for reduced row k.
    dealii::types::global_dof_index owned_first = 0;
    std::vector<long long>          row_code;
    bool                            cells_contiguous = true;

    // Reduced rows in the pattern of the full Jacobian (CSR over k, sorted
    // global columns) with their values. Per entry: the reduced number of the
    // column, or -(slot + 1) for the cell unknown of relevant cell `slot`.
    std::vector<unsigned int>                    row_start;
    std::vector<dealii::types::global_dof_index> row_column;
    std::vector<long long>                       row_column_kind;
    std::vector<double>                          row_value;
    // Reduced numbers of the traces of every relevant cell.
    std::vector<PetscInt> relevant_trace_reduced;

    // G column j for owned and ghost cells, indexed by cell unknowns.
    std::array<VectorType, n_traces> coupling_owned;
    std::array<VectorType, n_traces> coupling_ghosted;

    // J_tc rows of the owned reduced DoFs (CSR over k), for the reduced
    // right-hand side.
    std::vector<unsigned int> jtc_start; // positions in row_*
    std::vector<unsigned int> jtc_entry;

    // Pattern of S (CSR over k, global reduced columns, sorted).
    std::vector<unsigned int> pattern_start;
    std::vector<PetscInt>     pattern_column;

    std::unique_ptr<JunctionHeadReduction> junction_heads;

    Mat          reduced_matrix   = nullptr;
    KSP          ksp              = nullptr;
    Vec          reduced_rhs      = nullptr;
    Vec          reduced_solution = nullptr;
    unsigned int pattern_builds   = 0;
    bool         ready            = false;

    // Work vectors for solve().
    VectorType          cell_solution_owned;
    VectorType          cell_solution_ghosted;
    std::vector<double> cell_solution;

    void
    build_reduced_matrix(
      const std::vector<std::vector<std::pair<PetscInt, double>>> &rows,
      bool                                                         rebuild);

    void
    destroy_petsc_objects();
  };
} // namespace MetricFlowX

#endif
#endif
