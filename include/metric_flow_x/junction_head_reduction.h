#ifndef metric_flow_x_junction_head_reduction_h
#define metric_flow_x_junction_head_reduction_h

#include <metric_flow_x/config.h>

#ifdef METRIC_FLOW_X_WITH_PETSC

#  include <deal.II/base/index_set.h>
#  include <deal.II/base/mpi_stub.h>

#  include <deal.II/lac/petsc_vector.h>

#  include <petscksp.h>

#  include <array>
#  include <utility>
#  include <vector>

namespace MetricFlowX
{
  /**
   * Solve the trace system S x = b of CondensedJacobian through one unknown
   * per junction.
   *
   * At a junction with K branches i = 0..K-1 and branch traces (a_i, u_i),
   * the Newton rows are, by position (see
   * assemble_jacobian_trace_junction_block()):
   *  - row a_0:             mass conservation, couples all branch vessels;
   *  - row u_{i-1}, i >= 1: head equality h_0 . t_0 + c_i . t_i = rho_i;
   *  - row u_{K-1}:         compatibility of branch 0, own vessel only;
   *  - row a_i, i >= 1:     compatibility of branch i, own vessel only.
   * With the auxiliary unknown dH = h_0 . t_0 every branch end gets two
   * equations in its own traces: its compatibility row and
   * c_i . t_i = rho_i - dH (i >= 1) or h_0 . t_0 - dH = 0 (i = 0). A vessel
   * whose two ends are junctions or boundaries (whose rows couple only to its
   * own traces and capacitor pressure) is then solved locally,
   * t_v = y_v + P_v dH, and the mass rows become the junction system
   * K dH = b_mass - m . y, factorized with MUMPS. This is an exact
   * reformulation of S x = b.
   *
   * setup() returns false (on all ranks) if the rows do not have this
   * structure, e.g. vessels split into several cells or terminals coupled to
   * each other; the caller then solves with S itself.
   */
  class JunctionHeadReduction
  {
  public:
    enum class FaceKind
    {
      boundary,
      interior
    };

    struct Vessel
    {
      // Reduced numbers of the (A_hat, U_hat) traces at the two faces, and
      // the face kind when the face is not a junction.
      std::array<std::pair<PetscInt, PetscInt>, 2> traces;
      std::array<FaceKind, 2>                      kind;
      // Reduced number of the capacitor pressure, or -1.
      PetscInt capacitor = -1;
    };

    // Reduced numbers of the branch traces of a junction, in the order of
    // the junction's half-faces.
    struct Junction
    {
      std::vector<PetscInt> a, u;
    };

    // `vessels` are the owned cells; `junctions` every junction touching an
    // owned cell or owning a mass row here; `relevant` the reduced numbers of
    // the traces of all locally relevant cells.
    JunctionHeadReduction(MPI_Comm                     communicator,
                          PetscInt                     reduced_begin,
                          PetscInt                     n_local,
                          PetscInt                     n_reduced,
                          const std::vector<Vessel>   &vessels,
                          const std::vector<Junction> &junctions,
                          const std::vector<PetscInt> &relevant);

    ~JunctionHeadReduction();

    JunctionHeadReduction(const JunctionHeadReduction &) = delete;
    JunctionHeadReduction &
    operator=(const JunctionHeadReduction &) = delete;

    // False on all ranks if the structure is not supported (see above).
    bool
    supported() const
    {
      return structure_supported;
    }

    // Rows of S for the owned reduced DoFs (sorted columns). Returns false on
    // all ranks if the rows do not have the expected structure or a vessel
    // block is singular.
    bool
    setup(const std::vector<std::vector<std::pair<PetscInt, double>>> &rows);

    // x = S^{-1} b on the owned reduced DoFs.
    void
    solve(const double *b, double *x);

    PetscInt
    n_junctions() const
    {
      return n_junctions_global;
    }

    unsigned int
    n_pattern_builds() const
    {
      return pattern_builds;
    }

  private:
    using GhostedVector = dealii::PETScWrappers::MPI::Vector;

    MPI_Comm communicator;
    PetscInt reduced_begin, n_local, n_reduced;
    bool     structure_supported = true;

    std::vector<PetscInt> range_begin; // reduced ownership, size n_ranks + 1

    bool
    owned(const PetscInt p) const
    {
      return p >= reduced_begin && p < reduced_begin + n_local;
    }

    // ---- Junctions
    std::vector<Junction> junctions;
    std::vector<PetscInt> junction_number; // global, per junction
    std::vector<unsigned> owned_junctions; // indices of junctions owned here
    PetscInt junction_begin = 0, n_junctions_local = 0, n_junctions_global = 0;

    // ---- Vessels and their local systems
    struct VesselSystem
    {
      std::vector<PetscInt> unknowns;   // reduced numbers
      std::array<int, 2>    junction{}; // junction index per face, or -1
      std::array<int, 2>    branch{};
      // Per equation: row providing the right-hand side, or -1 for zero.
      std::vector<PetscInt> rhs_row;
      // Per face: (equation, coefficient) of dH in the equation.
      std::array<std::pair<int, double>, 2> head_equation{};
      std::vector<double>                   lu, row_scale, p0, p1;
      std::vector<int>                      pivots;
    };
    std::vector<Vessel>       vessels;
    std::vector<VesselSystem> systems;

    // Rows of S owned elsewhere that the owned vessels need.
    std::vector<PetscInt>              needed_rows;  // sorted
    std::vector<std::vector<PetscInt>> rows_to_send; // per rank
    std::vector<std::vector<std::pair<PetscInt, double>>> remote_rows;

    // Ghosted vectors in the reduced numbering.
    dealii::IndexSet owned_set, ghost_rows, ghost_relevant;
    GhostedVector    rhs, local_solution, coupling0, coupling1, end0, end1;
    // Ghosted vector in the junction numbering.
    dealii::IndexSet junction_owned_set, junction_ghosts;
    GhostedVector    heads;

    // Mass rows of the owned junctions.
    std::vector<unsigned int> mass_start;
    std::vector<PetscInt>     mass_column;
    std::vector<double>       mass_value;

    // Junction system.
    std::vector<unsigned int> pattern_start;
    std::vector<PetscInt>     pattern_column;
    Mat                       matrix         = nullptr;
    KSP                       ksp            = nullptr;
    Vec                       k_rhs          = nullptr;
    Vec                       k_result       = nullptr;
    unsigned int              pattern_builds = 0;

    const std::vector<std::pair<PetscInt, double>> *
    find_row(
      PetscInt                                                     row,
      const std::vector<std::vector<std::pair<PetscInt, double>>> &rows) const;

    void
    exchange_rows(
      const std::vector<std::vector<std::pair<PetscInt, double>>> &rows);

    void
    build_matrix(
      const std::vector<std::vector<std::pair<PetscInt, double>>> &k_rows,
      bool                                                         rebuild);

    void
    destroy_petsc_objects();
  };
} // namespace MetricFlowX

#endif
#endif
