#ifndef METRIC_FLOW_X_BLOOD_FLOW_SYSTEM_H
#define METRIC_FLOW_X_BLOOD_FLOW_SYSTEM_H

#include <deal.II/base/config.h>

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/function_parser.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/fe_values_extractors.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/fe_values.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <metric_flow_x/compatibility/fully_distributed_tria.h>
#include <metric_flow_x/config.h>
#include <metric_flow_x/io/table_output.h>
#include <metric_flow_x/local_jacobian_target.h>
// Include only the backend selected when the library was built.
#ifdef METRIC_FLOW_X_WITH_PETSC
#  include <deal.II/lac/petsc_precondition.h>
#  include <deal.II/lac/petsc_solver.h>
#  include <deal.II/lac/petsc_sparse_matrix.h>
#  include <deal.II/lac/petsc_vector.h>
#else
#  include <deal.II/lac/trilinos_precondition.h>
#  include <deal.II/lac/trilinos_solver.h>
#  include <deal.II/lac/trilinos_sparse_matrix.h>
#  include <deal.II/lac/trilinos_vector.h>
#endif
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <deal.II/sundials/ida.h>

#include <boost/serialization/map.hpp>
#include <boost/serialization/set.hpp>
#include <boost/serialization/string.hpp>
#include <boost/serialization/vector.hpp>
#include <boost/serialization/version.hpp>

#include <metric_flow_x/inflow_series.h>
#include <metric_flow_x/parsed_tools/constants.h>
#include <metric_flow_x/parsed_tools/function.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "metric_flow_x/local_vector_access.h"

void
test();

namespace MetricFlowX
{
  using dealii::AffineConstraints;
  using dealii::CellId;
  using dealii::ComponentMask;
  using dealii::ConditionalOStream;
  using dealii::DoFHandler;
  using dealii::DynamicSparsityPattern;
  using dealii::FE_DGQ;
  using dealii::FEInterfaceValues;
  using dealii::FESystem;
  using dealii::FEValues;
  using dealii::FiniteElement;
  using dealii::FullMatrix;
  using dealii::IndexSet;
  using dealii::ParameterAcceptor;
  using dealii::ParameterHandler;
  using dealii::Point;
  using dealii::Quadrature;
  using dealii::SolverControl;
  using dealii::Tensor;
  using dealii::TimerOutput;
  using dealii::Triangulation;
  using dealii::update_gradients;
  using dealii::update_JxW_values;
  using dealii::update_normal_vectors;
  using dealii::update_quadrature_points;
  using dealii::update_values;
  using dealii::UpdateFlags;
  using dealii::Vector;
  using dealii::VectorOperation;
  namespace DoFTools           = dealii::DoFTools;
  namespace FEValuesExtractors = dealii::FEValuesExtractors;
  namespace SUNDIALS           = dealii::SUNDIALS;
  namespace SparsityTools      = dealii::SparsityTools;
#ifdef METRIC_FLOW_X_WITH_PETSC
  namespace PETScWrappers = dealii::PETScWrappers;
#else
  namespace TrilinosWrappers = dealii::TrilinosWrappers;
#endif
  namespace numbers   = dealii::numbers;
  namespace parallel  = dealii::parallel;
  namespace types     = dealii::types;
  namespace Utilities = dealii::Utilities;

  // ---------------------------------------------------------------------------
  // Linear algebra backend.
  //
  // CMake selects the backend and installs that choice in config.h so embedded
  // consumers use the same public vector/matrix types as the shared library.
  // ---------------------------------------------------------------------------
  namespace LA
  {
#ifdef METRIC_FLOW_X_WITH_PETSC
    namespace MPI
    {
      using Vector          = dealii::PETScWrappers::MPI::Vector;
      using SparseMatrix    = dealii::PETScWrappers::MPI::SparseMatrix;
      using PreconditionILU = dealii::PETScWrappers::PreconditionILU;
    } // namespace MPI
    class SolverGMRES : public dealii::PETScWrappers::SolverGMRES
    {
    public:
      using dealii::PETScWrappers::SolverGMRES::SolverGMRES;

    protected:
      void
      set_solver_type(KSP &ksp) const override
      {
        dealii::PETScWrappers::SolverGMRES::set_solver_type(ksp);
        // Classical Gram-Schmidt can lose orthogonality on the scaled DAE
        // systems. PETSc options are applied after these defaults.
        const auto error = KSPGMRESSetOrthogonalization(
          ksp, KSPGMRESModifiedGramSchmidtOrthogonalization);
        AssertThrow(error == 0,
                    dealii::ExcMessage("PETSc GMRES setup error " +
                                       std::to_string(error)));
      }
    };
#elif defined(DEAL_II_WITH_TRILINOS)
    namespace MPI
    {
      using Vector          = dealii::TrilinosWrappers::MPI::Vector;
      using SparseMatrix    = dealii::TrilinosWrappers::SparseMatrix;
      using PreconditionILU = dealii::TrilinosWrappers::PreconditionILU;
    } // namespace MPI
    using SolverGMRES = dealii::SolverGMRES<MPI::Vector>;
#else
#  error DEAL_II_WITH_PETSC or DEAL_II_WITH_TRILINOS required
#endif
  } // namespace LA

  using BloodFlowParameters = ParsedTools::Constants;

  template <int dim, int spacedim>
  class BloodFlowIDARunner;

  // ---------------------------------------------------------------------------
  // Distributed linear algebra types.
  //
  // Every unknown of the system is a DoF of `dof_handler_` (components 0,1
  // carry the cell values A, U; components 2,3 carry the face traces A_hat,
  // U_hat; component 4 carries RCR capacitor pressures). Ownership of
  // an unknown is consequently the ownership of the cell that carries it, as
  // determined by the Triangulation partitioning, and this class defines no
  // second ownership rule.
  //
  // SUNDIALS::IDA is instantiated for both LA::MPI::Vector alternatives, so the
  // time integrator follows the backend choice without any further work.
  // ---------------------------------------------------------------------------
  using VectorType = LA::MPI::Vector;
  using MatrixType = LA::MPI::SparseMatrix;

  // ---------------------------------------------------------------------------
  // JacobianSink
  //
  // Destination of the Jacobian block assembly: the distributed matrix, or a
  // LocalJacobianTarget (e.g. the per-cell storage of CondensedJacobian) that
  // receives the same entries without a global sparse matrix. The overloads
  // mirror the matrix add() calls of the block assembly; rows are locally
  // owned.
  // ---------------------------------------------------------------------------
  class JacobianSink
  {
  public:
    explicit JacobianSink(MatrixType &matrix)
      : matrix(&matrix)
    {}

    void
    route_to(LocalJacobianTarget *target)
    {
      local = target;
    }

    void
    add(const types::global_dof_index row,
        const types::global_dof_index column,
        const double                  value)
    {
      if (local)
        local->add(row, column, value);
      else
        matrix->add(row, column, value);
    }

    void
    add(const types::global_dof_index  row,
        const types::global_dof_index  n_columns,
        const types::global_dof_index *columns,
        const double                  *values,
        const bool                     elide_zero_values      = false,
        const bool                     col_indices_are_sorted = false)
    {
      if (local)
        local->add_row(row, n_columns, columns, values);
      else
        matrix->add(row,
                    n_columns,
                    columns,
                    values,
                    elide_zero_values,
                    col_indices_are_sorted);
    }

    void
    add(const std::vector<types::global_dof_index> &indices,
        const FullMatrix<double>                   &values)
    {
      if (local)
        {
          for (unsigned int i = 0; i < indices.size(); ++i)
            local->add_row(indices[i],
                           indices.size(),
                           indices.data(),
                           &values(i, 0));
        }
      else
        matrix->add(indices, values);
    }

    // this += factor * other, for a matrix with locally owned rows.
    void
    add(const double factor, const MatrixType &other)
    {
      if (local)
        {
          const auto range = other.local_range();
#ifdef METRIC_FLOW_X_WITH_PETSC
          // Read the rows directly: end(row) of deal.II's PETSc iterators
          // scans all following empty rows, which is quadratic for the
          // sparse invariant matrices.
          const Mat matrix = static_cast<Mat>(other);
          for (auto row = range.first; row < range.second; ++row)
            {
              PetscInt           n_columns;
              const PetscInt    *columns;
              const PetscScalar *values;
              const PetscInt     petsc_row = row;
              AssertThrow(
                MatGetRow(matrix, petsc_row, &n_columns, &columns, &values) ==
                  0,
                dealii::ExcMessage("MatGetRow failed."));
              for (PetscInt e = 0; e < n_columns; ++e)
                if (values[e] != 0.0)
                  local->add(row, columns[e], factor * values[e]);
              MatRestoreRow(matrix, petsc_row, &n_columns, &columns, &values);
            }
#else
          for (auto row = range.first; row < range.second; ++row)
            for (auto entry = other.begin(row); entry != other.end(row);
                 ++entry)
              if (entry->value() != 0.0)
                local->add(row, entry->column(), factor * entry->value());
#endif
        }
      else
        matrix->add(factor, other);
    }

  private:
    MatrixType          *matrix;
    LocalJacobianTarget *local = nullptr;
  };

  // ---------------------------------------------------------------------------
  // FaceTraceDof
  //
  // One (A_hat, U_hat) trace pair lives on every unique face of the mesh.  In
  // 1-D (dim=1, spacedim=3) a face is a single vertex, so there is exactly one
  // quadrature point on it and one pair of scalar unknowns per face.
  //
  // The pair is addressed by the canonical face key (CellId,
  // local_face_number), where the canonical side of an interior face is the one
  // whose CellId compares less among the two neighbours.  Both indices are DoFs
  // of the FESystem, owned by the rank owning the canonical cell.
  // ---------------------------------------------------------------------------
  struct FaceTraceDof
  {
    types::global_dof_index a_hat_dof = numbers::invalid_dof_index;
    types::global_dof_index u_hat_dof = numbers::invalid_dof_index;
  };

  // ---------------------------------------------------------------------------
  // Scratch / copy-data structures for cell and face integrals.
  // ---------------------------------------------------------------------------
  template <int dim, int spacedim>
  struct BloodFlowScratchData
  {
    BloodFlowScratchData(
      const FiniteElement<dim, spacedim> &fe_,
      const Quadrature<dim>              &quadrature,
      const Quadrature<dim - 1>          &quadrature_face,
      const UpdateFlags update_flags = update_values | update_gradients |
                                       update_quadrature_points |
                                       update_JxW_values,
      const UpdateFlags interface_update_flags = update_values |
                                                 update_gradients |
                                                 update_quadrature_points |
                                                 update_JxW_values |
                                                 update_normal_vectors)
      : fe_values(fe_, quadrature, update_flags)
      , fe_interface_values(fe_, quadrature_face, interface_update_flags)
    {}

    BloodFlowScratchData(const BloodFlowScratchData<dim, spacedim> &src)
      : fe_values(src.fe_values.get_fe(),
                  src.fe_values.get_quadrature(),
                  src.fe_values.get_update_flags())
      , fe_interface_values(src.fe_interface_values.get_fe(),
                            src.fe_interface_values.get_quadrature(),
                            src.fe_interface_values.get_update_flags())
    {}

    FEValues<dim, spacedim>          fe_values;
    FEInterfaceValues<dim, spacedim> fe_interface_values;
  };

  struct BloodFlowCopyDataFace
  {
    FullMatrix<double>                   cell_matrix;
    Vector<double>                       cell_rhs;
    std::vector<types::global_dof_index> joint_dof_indices;
  };

  struct BloodFlowCopyData
  {
    FullMatrix<double>                   cell_matrix;
    Vector<double>                       cell_rhs;
    std::vector<types::global_dof_index> local_dof_indices;
    std::vector<BloodFlowCopyDataFace>   face_data;

    template <class Iterator>
    void
    reinit(const Iterator &cell, const unsigned int dofs_per_cell)
    {
      cell_matrix.reinit(dofs_per_cell, dofs_per_cell);
      cell_rhs.reinit(dofs_per_cell);
      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);
    }
  };

  // ===========================================================================
  // Main class
  //
  // PARALLEL MODEL
  // --------------
  // The mesh is a parallel::fullydistributed::Triangulation built from a
  // description that is generated on a small number of group masters, so no
  // rank ever stores the entire fine mesh.  The ghost layer is the standard
  // vertex-adjacent one, which in 1-D means that a rank owning any cell
  // incident to a vertex also stores every other cell incident to that vertex.
  // Junction coupling therefore never needs data beyond the locally relevant
  // range.
  //
  // Assembly obeys a single rule: a rank writes exactly those rows of the
  // residual and of the Jacobian whose index it owns, and reads everything else
  // from ghosted vectors.  The rows of a junction with K incident vessels are
  // distributed over the incident half-faces rather than assigned to one owner:
  //
  //   row u_hat_i  : Riemann compatibility along vessel i,      i = 0 ... K-1
  //   row a_hat_0  : mass conservation over the whole junction
  //   row a_hat_i  : total-head continuity vessel 0 <-> i,      i = 1 ... K-1
  //
  // Each of these rows belongs to the rank owning vessel i's incident cell, and
  // that rank can read all K states from its ghost layer.  Every contribution
  // is consequently produced by exactly one rank and no reduction is needed to
  // close the junction equations.
  // ===========================================================================
  template <int dim, int spacedim = dim>
  class BloodFlowSystem : public ParameterAcceptor
  {
  public:
    template <int, int>
    friend class BloodFlowIDARunner;

    BloodFlowSystem(const MPI_Comm comm = MPI_COMM_WORLD);

    enum class Component
    {
      area,
      velocity,
      area_trace,
      velocity_trace,
      capacitor_pressure
    };

    /** Context passed to the externally supplied pressure provider.
     *
     * The point is a physical point in the embedded vessel geometry.  The
     * provider is evaluated independently on each MPI rank for the local
     * quadrature points, faces, and junctions needed by assembly.
     */
    struct PressureEvaluationPoint
    {
      double          time = 0.0;
      Point<spacedim> point;
      unsigned int    vessel_id = numbers::invalid_unsigned_int;
      CellId          cell_id;
    };

    /** A prescribed surrounding/external pressure, in the pressure units of
     * the input data (Pa in the supplied SI fixtures).
     *
     * The callable is copied into BloodFlowSystem, so it may be a temporary or
     * a stateful value object.  It may be replaced between nonlinear residual
     * or Jacobian evaluations, but must not be modified concurrently with an
     * assembly.  MPI ranks must provide equivalent deterministic functions;
     * no pressure field communication is performed by this class. Connected
     * terminal pressures are sampled by their owners and exchanged as scalars.
     *
     * The returned value is added to the tube-law pressure:
     *
     *   p_internal(A) = p_tube(A) + p_external(t, x, vessel_id).
     *
     * This is an external datum, not a BloodFlowSystem state variable.  Its
     * derivative with respect to A, y, and ydot is therefore zero.
     * State differentiation holds provider values fixed, but includes the
     * dependence of HLL pressure-flux weights on native flow state. There is
     * no pressure-provider contribution to dF/dydot.
     */
    using ExternalPressureProvider =
      std::function<double(const PressureEvaluationPoint &)>;

    /** Native cell quadrature for wall exchange. The weight is a length in
     * the reference vessel geometry. Positive exchange leaves the vessel.
     */
    struct WallExchangePoint
    {
      typename DoFHandler<dim, spacedim>::active_cell_iterator cell;
      PressureEvaluationPoint                                  location;
      double                                                   weight;
      unsigned int                                             quadrature_index;
    };

    using WallExchangeProvider =
      std::function<double(const WallExchangePoint &)>;
    using WallExchangeBasisProvider =
      std::function<std::vector<std::pair<types::global_dof_index, double>>(
        const WallExchangePoint &)>;
    using WallExchangeEntryVisitor = std::function<
      void(types::global_dof_index, types::global_dof_index, double)>;

    struct WallExchangePressure
    {
      double                                                  value;
      std::vector<std::pair<types::global_dof_index, double>> area_derivative;
    };

    /** Evaluate the native tube pressure and its area derivative at one
     * wall exchange point. The caller adds any coupled external pressure.
     */
    WallExchangePressure
    wall_exchange_pressure(const WallExchangePoint &point,
                           const VectorType        &state) const;

    /** Visit the cell quadrature points owned by this rank. Couplings can use
     * the same weights to transfer the exchanged volume to their other domain.
     */
    void
    visit_wall_exchange_points(
      double                                                time,
      const std::function<void(const WallExchangePoint &)> &visit) const;

    /** Add the exchange part of F = M*ydot - R. The provider returns volume
     * per time per vessel length. The continuity term is +psi. By default
     * exchange transports zero axial momentum, giving -U*psi/A in the
     * velocity residual. With mean-velocity transport the velocity term
     * vanishes. No trace or capacitor rows are changed.
     *
     * State and destination have the native owned layout. Call collectively
     * after setup(). The provider is sampled on owned cells only.
     */
    void
    add_wall_exchange_residual(double                      time,
                               const VectorType           &state,
                               const WallExchangeProvider &exchange,
                               VectorType                 &destination) const;

    /** Visit the derivative of the wall contribution. The native visitor
     * receives the derivative at fixed exchange. The second visitor receives
     * its product with the supplied sparse derivative of exchange. The latter
     * uses columns chosen by the caller and can include native or coupled
     * fields. Both visitors receive owned rows and additive entries.
     */
    void
    visit_wall_exchange_jacobian(
      double                           time,
      const VectorType                &state,
      const WallExchangeProvider      &exchange,
      const WallExchangeBasisProvider &exchange_basis,
      const WallExchangeEntryVisitor  &native,
      const WallExchangeEntryVisitor  &coupled) const;

    /** Nonzero derivatives of external pressure with respect to caller-owned
     * global coefficients. Repeated columns have additive semantics. */
    using ExternalPressureBasis =
      std::vector<std::pair<types::global_dof_index, double>>;

    using ExternalPressureBasisProvider =
      std::function<ExternalPressureBasis(const PressureEvaluationPoint &)>;

    using ExternalPressureJacobianEntryVisitor = std::function<
      void(types::global_dof_index, types::global_dof_index, double)>;

    struct VesselProperties
    {
      double a0                = 0.0;
      double r_d               = 0.0;
      double a_d               = 0.0;
      double E                 = 0.0;
      double h_wall            = 0.0;
      double p_d               = 0.0;
      double p0                = 0.0;
      double L                 = 0.0;
      double r_in              = 0.0;
      double r_out             = 0.0;
      double dynamic_viscosity = 0.0; // Pa s; optional per-vessel VTK value
      // Retain the serialized shape of older square-root checkpoints.
      struct CheckpointWall
      {
        template <class Archive>
        void
        serialize(Archive &archive, const unsigned int)
        {
          int      type = 0;
          archive &type;
          AssertThrow(type == 0,
                      dealii::ExcMessage("Unsupported checkpoint wall model."));
          for (unsigned int i = 0; i < 9; ++i)
            {
              double   coefficient = 0.;
              archive &coefficient;
            }
        }
      };

      template <class Archive>
      void
      serialize(Archive &archive, const unsigned int)
      {
        CheckpointWall wall;
        archive &a0 &r_d &a_d &E &h_wall &p_d &p0 &L &r_in &r_out
          &dynamic_viscosity &wall;
      }
    };

    /** Native R1/R2 in Pa s/m^3, C in m^3/Pa and P_out in Pa. */
    struct RCRPhysics
    {
      double      R1 = 0., R2 = 0., C = 0., P_out = 0.;
      std::string label;
      /** Optional reservoir pressure in Pa. Empty preserves constant P_out.
       * This known time-dependent datum is distinct from wall pressure.
       */
      InflowSeries outlet_pressure_series = {};

      double
      outlet_pressure(const double t) const
      {
        return outlet_pressure_series.empty() ? P_out :
                                                outlet_pressure_series.value(t);
      }

      template <class Archive>
      void
      serialize(Archive &archive, const unsigned int version)
      {
        archive &R1 &R2 &C &P_out &label;
        if (version > 0)
          archive &outlet_pressure_series;
        else if constexpr (Archive::is_loading::value)
          outlet_pressure_series = {};
      }
    };

    struct TerminalConnection
    {
      types::boundary_id boundary0 = 0, boundary1 = 0;
      double             resistance = 0.;

      template <class Archive>
      void
      serialize(Archive &archive, const unsigned int)
      {
        archive &boundary0 &boundary1 &resistance;
      }
    };

    /** Replicated coefficient tables for an externally prepared mesh.
     * These contain no vertex coordinates or cell connectivity. Vessel keys
     * are compact execution material ids 0,...,N-1, independent of a caller's
     * physical identifiers. Boundary 0 is inflow and 255 denotes a junction.
     */
    struct NetworkPhysics
    {
      std::map<unsigned int, VesselProperties> vessels;
      std::map<types::boundary_id, RCRPhysics> terminals;
      std::vector<TerminalConnection>          terminal_connections;
      /** Degree-one endpoints with exactly zero outward flow. These must not
       * appear in terminals or terminal_connections. They introduce no
       * capacitor pressure or downstream reservoir. */
      std::set<types::boundary_id> sealed_terminals;

      template <class Archive>
      void
      serialize(Archive &archive, const unsigned int)
      {
        archive &vessels &terminals &terminal_connections &sealed_terminals;
      }
    };

    /** Coarse edge of an already prepared mesh. Node numbers are identities,
     * not coordinates: coincident disconnected endpoints keep distinct ids. */
    struct InitialGraphCell
    {
      unsigned int node0, node1, vessel_id;

      template <class Archive>
      void
      serialize(Archive &archive, const unsigned int)
      {
        archive &node0 &node1 &vessel_id;
      }
    };

    /** Replicated initialization metadata for the existing triangulation.
     * Cell keys are its exact coarse CellIds and vessel ids are its compact
     * material ids. Points are endpoint metadata, not a second mesh.
     * Boundaries identify every degree-one endpoint, including explicit seals;
     * internal/junction nodes have no boundary record. */
    struct InitialGraph
    {
      std::vector<Point<spacedim>>                      points;
      std::map<types::coarse_cell_id, InitialGraphCell> cells;
      std::map<unsigned int, types::boundary_id>        boundaries;

      template <class Archive>
      void
      serialize(Archive &archive, const unsigned int)
      {
        archive &points &cells &boundaries;
      }
    };

    /** Collectively publish a self-contained checkpoint by atomic directory
     * rename. The destination and its .incomplete staging directory must not
     * exist. Uses native deal.II mesh serialization and Boost archives.
     * The complete state and its derivative are recorded at exactly t.
     * External std::function pressure providers must be archived by their
     * owning application, detached for this call, and reattached after load.
     * Optional prepare_additional_data receives the staging directory after
     * native state transfer registration and before mesh.save(). It can write
     * application metadata and register more SolutionTransfer objects. Keep
     * those objects alive through this call, and restore them in the same
     * order with load_checkpoint's hook. All ranks call both hooks.
     */
    void
    save_checkpoint(const std::string &directory,
                    double             t,
                    const VectorType  &state,
                    const VectorType  &derivative,
                    const std::function<void(const std::string &)>
                      &prepare_additional_data = {}) const;

    /** Restore into a fresh object after registering application parameters.
     * No original input files are read. Requires the same MPI size, backend,
     * deal.II version and compatible MetricFlowX executable. Restores time,
     * solution and solution_dot; leaves the configured initial time intact
     * so a runner can recover the original output/tolerance schedule.
     * Reinitialize IDA at time using the restored pair, without CalcIC.
     * restore_additional_data receives the committed checkpoint directory
     * after native setup and state deserialization.
     */
    void
    load_checkpoint(const std::string &directory,
                    const std::function<void(const std::string &)>
                      &restore_additional_data = {});

    /** Replay another checkpoint of the same history into this set-up object.
     * Collectively replaces time, solution and solution_dot by the pair stored
     * in directory. The object must already be set up, for example by
     * load_checkpoint() or setup(), on the mesh the history was written with.
     * The checkpoint mesh is loaded into a temporary triangulation and must
     * match this object's locally owned cells (CellId, vertices, material and
     * boundary ids) and active finite element indices. Parameters, physics,
     * inflow and the configured initial time are not read or changed, and no
     * system setup is repeated. Application data appended through
     * prepare_additional_data is not read. If any check fails, this object is
     * left unchanged.
     */
    void
    load_checkpoint_state(const std::string &directory);

    /** Collectively publish selected fields of a native pair at time t, for
     * one-way couplings that replay a run. fields is a subset of "area" (cell
     * area A), "velocity" (cell velocity U) and "pressure" (nodal physical
     * pressure at the cell area support points, as compute_pressure()). Each
     * rank stores only the field values on its locally owned cells, in
     * CellId order, with a fingerprint of their ids, vertices and finite
     * elements; no mesh, physics or parameters are written. The directory is
     * committed atomically like a checkpoint and must not exist.
     */
    void
    save_coupling_fields(const std::string              &directory,
                         double                          t,
                         const VectorType               &state,
                         const VectorType               &derivative,
                         const std::vector<std::string> &fields) const;

    /** Read one field written by save_coupling_fields() into values and
     * return its time. values must have the layout of make_state(); the
     * field's DoFs (cell area DoFs for area and pressure, cell velocity DoFs
     * for velocity) are overwritten and all others set to zero. This object
     * must hold the writer's mesh with the same partition and MPI size, for
     * example after load_checkpoint() of a checkpoint of the same run. No
     * parameters are parsed and no system setup is repeated. Collective.
     */
    double
    load_coupling_field(const std::string &directory,
                        const std::string &field,
                        VectorType        &values) const;

    /** Native pair and physical time restored by load_checkpoint() or
     * load_checkpoint_state(). */
    const VectorType &
    state() const
    {
      return solution;
    }

    const VectorType &
    state_derivative() const
    {
      return solution_dot;
    }

    double
    get_time() const
    {
      return time;
    }

    /** Area regularization floor in m^2. Set through "Minimum positive area"
     * before either file-based or in-memory setup. */
    double
    get_minimum_positive_area() const
    {
      return minimum_positive_area_;
    }

    void
    initialize_params(const std::string &filename = "");

    /** Read parameters and write their snapshot to an explicit path.
     * Parent directories are created by rank zero. An empty output filename
     * disables the snapshot. Call collectively; write failures are reported
     * on every rank.
     */
    void
    initialize_params(const std::string &filename,
                      const std::string &output_filename);

    void
    setup();

    /** Initialize the final mesh using an external mesh/property owner.
     *
     * Called collectively with the unrefined input mesh (including material
     * and boundary ids) and the requested global refinement count. The
     * callback must populate triangulation() before returning, preserving
     * the physical network and its ids. It is responsible for refinement and
     * partitioning; native DoFs are distributed only after it returns.
     */
    using MeshInitializer =
      std::function<void(const Triangulation<dim, spacedim> &, unsigned int)>;

    void
    setup(const MeshInitializer &initialize_mesh);

    /** Set up native DoFs on the already populated triangulation().
     * Called collectively with identical coefficient tables on every rank.
     * The caller owns refinement, partitioning and material/boundary ids.
     * No input file or serial copy of the mesh is required. This path uses
     * the native rest seed and consistency preparation. Use the graph overload
     * for a requested steady-network initial guess.
     */
    void
    setup(const NetworkPhysics &physics);

    /** Set up the same prepared mesh with explicit coarse-graph metadata.
     * Collectively requires identical physics and graph on all ranks. Allows
     * Initial state source = steady network and reuses the native hydraulic
     * seed, tube-law inverse and trace correction. This is an initial guess,
     * not a coupled equilibrium or a replacement nonlinear solver.
     * Restored checkpoints do not require this initialization-only metadata. */
    void
    setup(const NetworkPhysics &physics, const InitialGraph &initial_graph);

    /** Query the parsed initial-state policy before optional graph capture. */
    bool
    requests_steady_network_initialization() const
    {
      return initial_state_source == "steady network";
    }


    VectorType
    make_state() const;

    /** Absolute IDA tolerances in area, velocity and capacitor-pressure units.
     */
    VectorType
    make_absolute_tolerances() const;

    /** Sampled maximum |U|/c per vessel, including boundary traces. Collective.
     */
    std::map<unsigned int, double>
    maximum_mach_numbers(const VectorType &state);

    /** Collective domain check for a trial state before IDA assembly.
     * Rejects nonfinite unknowns, nonpositive areas and non-hyperbolic
     * states at cell quadrature points and both cell/trace face states.
     */
    bool
    has_admissible_wall_states(const VectorType &state) const;

    void
    report_flow_regime(const VectorType &state, const double t);


    void
    reinit_state(VectorType &state) const;

    void
    initialize_state(VectorType &state, const double t0);

    void
    initialize_state_derivative(VectorType &state_dot, const double t0) const;

    /** Prepare and verify F(t0,state,state_dot)=0 before time integration.
     * The optional rigid hydraulic graph is a warm start, followed by native
     * algebraic correction and differential mass-block reconstruction.
     */
    void
    initialize_consistent_state(VectorType  &state,
                                VectorType  &state_dot,
                                const double t0);

    struct InitialStateDiagnostics
    {
      unsigned int trace_iterations    = 0;
      unsigned int largest_trace_block = 0;
      double       algebraic_defect    = 0.;
      double       differential_defect = 0.;
    };

    const InitialStateDiagnostics &
    initial_state_diagnostics() const
    {
      return initial_state_diagnostics_;
    }


    parallel::fullydistributed::Triangulation<dim, spacedim> &
    triangulation();

    const parallel::fullydistributed::Triangulation<dim, spacedim> &
    triangulation() const;

    const DoFHandler<dim, spacedim> &
    dof_handler() const;

    /** The interior element. For cell-local sizes and shape functions use
     * cell->get_fe(), which includes the capacitor on terminal cells. */
    const FiniteElement<dim, spacedim> &
    finite_element() const;

    const AffineConstraints<double> &
    constraints() const;

    MPI_Comm
    mpi_communicator() const;

    const IndexSet &
    locally_owned_dofs() const;

    const IndexSet &
    locally_relevant_dofs() const;

    const IndexSet &
    differential_dofs() const;

    const IndexSet &
    algebraic_dofs() const;

    const IndexSet &
    component_dofs(const Component component) const;

    FEValuesExtractors::Scalar
    area_extractor() const;

    FEValuesExtractors::Scalar
    velocity_extractor() const;

    /** Reference area of the vessel wall at point x of cell, in m^2.
     *
     * This is the tapered diastolic area a_d(x) = pi r(x)^2, with the radius
     * interpolated linearly in arc length between r_in and r_out of the
     * cell's vessel (the vessel a_d when no taper is given). Every wall law
     * is evaluated relative to this area: the square-root law gives the
     * transmural pressure p0 + p_d at A = a_d(x). VesselProperties::a0 does not
     * enter the flow equations; couplings that need the wall reference
     * configuration should use this function, not a0.
     *
     * cell is a locally owned or ghost cell of dof_handler(). Requires a set-up
     * object, including one restored by load_checkpoint().
     */
    double
    reference_area(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const Point<spacedim>                                          &x) const;

    /** Interpolate reference_area() into a native vector with the layout of
     * make_state(): the cell area DoFs hold a_d at their support points, the
     * area trace DoFs hold a_d at their face, and all other DoFs are zero.
     * area must have the locally owned DoFs of make_state(); it is
     * overwritten. Collective.
     */
    void
    interpolate_reference_area(VectorType &area) const;

    // Read the VTK file on the group masters, distribute the resulting
    // description, and broadcast the per-vessel and per-terminal data, which is
    // small enough to be replicated on every rank.
    void
    create_triangulation();

    void
    create_triangulation(const MeshInitializer &initialize_mesh);

    void
    setup_system();

    // Register the canonical (A_hat, U_hat) pair of every face touched by a
    // locally relevant cell, and collect the duplicate/canonical pairs that the
    // trace continuity rows tie together.  Called after distribute_dofs().
    void
    build_face_dof_map();

    void
    detect_junctions();

    void
    initialize_terminal_capacitors();

    // Residual F(t,y) for IDA; assembles the cell, trace, junction, continuity
    // and capacitor rows.
    void
    assemble_residual(const double      t,
                      const VectorType &y,
                      const VectorType &ydot,
                      VectorType       &residual);

    /** Add only the residual contribution of a prescribed external pressure.
     *
     * The contribution is evaluated at the supplied candidate state because
     * the native numerical flux may select a state-dependent wave-speed
     * branch.  The provider is passed explicitly and is never installed in
     * the BloodFlowSystem.  The operation has additive semantics:
     *
     *   destination += F_external_pressure(t, y, provider).
     */
    void
    add_external_pressure_residual(const double                    t,
                                   const VectorType               &y,
                                   const ExternalPressureProvider &provider,
                                   VectorType &destination) const;

    /** Visit dF/dp entries for a sparse, caller-owned pressure basis.
     *
     * The candidate flow state is held fixed. Each invocation supplies an
     * owned native residual row, a caller's global coefficient column and
     * an additive matrix entry. Entries may repeat. The provider need only
     * evaluate locally visible cells: connected-terminal stencils are sampled
     * by endpoint owners and exchanged using the native terminal layout.
     * This operation is collective and does not install either callback.
     */
    void
    visit_external_pressure_jacobian(
      const double                                t,
      const VectorType                           &y,
      const ExternalPressureBasisProvider        &provider,
      const ExternalPressureJacobianEntryVisitor &visitor) const;

    /** Add d(pressure-only F)/dy with provider values held fixed.
     * Destination must have the native state-Jacobian layout and sparsity.
     * HLL weights depend on flow state even though the provider itself does
     * not. This contribution is zero for LF and HLL-HDG fluxes.
     */
    void
    add_external_pressure_state_jacobian(
      const double                    t,
      const VectorType               &y,
      const ExternalPressureProvider &provider,
      MatrixType                     &destination) const;

    // Jacobian dF/dy + alpha * dF/dydot.
    // Add the Jacobian J = -dR/dy + alpha * M of assemble_jacobian() to
    // `target` entry by entry, without the distributed matrix. Not available
    // with an external pressure provider.
    // Global (A_hat, U_hat) trace DoFs of every junction known on this rank,
    // in the order of its half-faces (row placement as in
    // assemble_jacobian_trace_junction_block()).
    std::vector<
      std::vector<std::pair<types::global_dof_index, types::global_dof_index>>>
    junction_trace_dofs() const;

    void
    assemble_jacobian_into(const double         t,
                           const VectorType    &y,
                           const VectorType    &ydot,
                           const double         alpha,
                           LocalJacobianTarget &target);

    void
    assemble_jacobian(const double      t,
                      const VectorType &y,
                      const VectorType &ydot,
                      const double      alpha);
    void
    export_jacobian_matrix_market(const std::string &filename,
                                  const double       t,
                                  const double       alpha) const;

    std::string jacobian_export_filename = "";
    double      jacobian_export_time     = 0.0;
    bool        jacobian_exported        = false;

    void
    assemble_state_jacobian(const double      t,
                            const VectorType &y,
                            const VectorType &ydot);

    void
    assemble_derivative_jacobian(const double      t,
                                 const VectorType &y,
                                 const VectorType &ydot);

    const MatrixType &
    state_jacobian_matrix() const;

    /** Return the immutable owner of the most recently assembled state
     * Jacobian. The state Jacobian is reassembled for each new state; a
     * retained owner keeps its matrix version unchanged across later
     * assemblies and sparsity rebuilds.
     */
    std::shared_ptr<const MatrixType>
    state_jacobian_matrix_owner() const;

    const MatrixType &
    derivative_jacobian_matrix() const;

    /** Return the immutable owner of the current derivative Jacobian version.
     * A retained owner remains unchanged across sparsity rebuilds.
     * Copy-on-write detachment is collective:
     * if any rank retains its current version, every rank detaches before
     * writing. Retain the owner on every rank when using the distributed matrix
     * collectively.
     */
    std::shared_ptr<const MatrixType>
    derivative_jacobian_matrix_owner() const;

    bool
    derivative_jacobian_is_state_independent() const;

    // Build the global cell mass matrix (legacy entry point name).
    // The inverse is created lazily only by initialize_consistent_state().
    void
    build_per_cell_mass_inv();

    void
    compute_initial_solution(VectorType &dst, const double t);

    void
    initialize_trace_unknowns(VectorType &sol, const double t);

    void
    output_results(const VectorType  &y,
                   const VectorType  &pressure_vec,
                   const unsigned int cycle) const;

    void
    compute_pressure(const VectorType &y, VectorType &pressure_vec) const;

    /** Full pressure, including Kelvin--Voigt stress at the supplied rate. */
    void
    compute_pressure(const VectorType &y,
                     const VectorType &ydot,
                     VectorType       &pressure_vec,
                     const double      t) const;

    void
    compute_pressure(const VectorType &y,
                     VectorType       &pressure_vec,
                     const double      t) const;

    void
    compute_pressure(const VectorType               &y,
                     VectorType                     &pressure_vec,
                     const double                    t,
                     const ExternalPressureProvider &provider) const;

    void
    set_external_pressure_provider(ExternalPressureProvider provider);

    void
    clear_external_pressure_provider();

    double
    external_pressure(const PressureEvaluationPoint &evaluation) const;

    double
    pressure(const double area, const unsigned int vessel_id) const;

    // Physical pressure including the installed external-pressure provider.
    double
    pressure(const double           area,
             const unsigned int     vessel_id,
             const double           t,
             const Point<spacedim> &point) const;

    double
    pressure_derivative(const double area, const unsigned int vessel_id) const;

    double
    wave_speed(const double area, const unsigned int vessel_id) const;

    const VesselProperties &
    vessel_properties(const unsigned int vessel_id) const;

    void
    compute_theoretical_peak(VectorType &theoretical_peak) const;

    void
    compute_errors(const unsigned int k);

    // -----------------------------------------------------------------------
    // CSV diagnostics (ported from the pre-MetricFlowX run() loop)
    //
    //   HDG_IDA_Vessel_<vid>.csv : P, Q, A, U at each vessel midpoint
    //   mass_conservation.csv    : dV/dt vs. net boundary flux
    //   ida_statistics.csv       : IDA step / failure counts + BDF-order
    //                              histogram (one row per simulation)
    //   ida_step_history.csv     : one row per output time: internal IDA
    //                              steps and nonlinear iterations taken to
    //                              reach it (per interval and cumulative)
    //   scaling_timings.csv      : TimerOutput wall time per section,
    //                              tagged with the MPI process count
    //
    // Call sequence from the time-integration driver:
    //   open_output_files();                     // before ida.solve_dae()
    //   record_ida_step(ida, t);                 // first line of output_step
    //   write_output_step(t, sol);               // inside output_step
    //   finalize_output(ida, solve_wall_time);   // after ida.solve_dae()
    //   write_scaling_timings();                 // once, at program end
    //
    // Every one of these is collective: call it on all ranks.
    // -----------------------------------------------------------------------
    void
    open_output_files();

    void
    write_output_step(const double      t,
                      const VectorType &sol,
                      const VectorType *ydot = nullptr);

    // Per-output-time IDA bookkeeping.  Every field is identical on all ranks
    // because the time integration itself is global.
    struct IDAOutputRecord
    {
      double   output_time             = 0.0; // the output time we asked for
      double   ida_time                = 0.0; // IDA's internal time (>= output)
      long int steps_interval          = 0; // internal steps since last output
      long int steps_cumulative        = 0;
      long int nonlin_iters_interval   = 0; // Newton iters since last output
      long int nonlin_iters_cumulative = 0;
      long int nonlin_fails_interval   = 0; // nonlinear conv. failures
      long int err_test_fails_interval = 0; // local error-test failures
      long int residual_evals_interval = 0;
      long int lin_setups_interval     = 0; // setup_jacobian calls
      double   last_step_size          = 0.0;
      int      last_order              = 0;

      long int nonlin_fails_cumulative   = 0;
      long int err_test_fails_cumulative = 0;
      long int residual_evals_cumulative = 0;
      long int lin_setups_cumulative     = 0;
      long int jacobian_evals_cumulative = 0;
      long int linear_solves_cumulative  = 0;
      long int linear_iters_cumulative   = 0;
      double   minimum_step_size         = 0.;
      double   maximum_step_size         = 0.;
      bool     step_extrema_available    = false;
    };

    /** Snapshot of native IDA and actual application callback work.
     * Accepted-step extrema are available only after observing every step.
     */
    IDAOutputRecord
    current_ida_statistics(const SUNDIALS::IDA<VectorType> &ida,
                           const double                     output_time) const;

    /** Print one aligned row per accepted IDA output, independently of files.
     */
    void
    print_current_statistics(const SUNDIALS::IDA<VectorType> &ida,
                             const double                     output_time);

    void
    record_ida_step(const SUNDIALS::IDA<VectorType> &ida);

    void
    record_ida_step(const SUNDIALS::IDA<VectorType> &ida, const double t);

    const std::vector<IDAOutputRecord> &
    ida_output_history() const
    {
      return ida_history;
    }

    /** Observe accepted steps. For exact extrema, call from every residual
     * and output callback and set require_consecutive_steps=true. Output-only
     * clients remain supported but cannot recover skipped step extrema.
     */
    void
    poll_ida_internal_step(const SUNDIALS::IDA<VectorType> &ida,
                           const bool                       resync_time = false,
                           const bool require_consecutive_steps = false);

    void
    finalize_output(const SUNDIALS::IDA<VectorType> &ida,
                    const double                     solve_wall_time);

    void
    write_ida_statistics(const SUNDIALS::IDA<VectorType> &ida,
                         const double solve_wall_time) const;

    void
    write_scaling_timings() const;

    void
    check_mass_conservation(const VectorType &y,
                            const double      t,
                            const VectorType *ydot = nullptr) const;

    void
    open_csv_files();
    void
    write_csv_row(const double      t,
                  const VectorType &sol,
                  const VectorType *ydot = nullptr);
    void
    close_csv_files();

    enum class NumericalFluxType
    {
      HLL,
      HLL_HDG,
      LAX_FRIEDRICHS
    };

    /** Ordinary interior faces may transmit states or physical fluxes.
     * State transmission is the legacy default. Flux transmission permits
     * distinct side traces when prescribed external pressure is discontinuous.
     */
    enum class InteriorTransmission
    {
      state,
      flux
    };

    void
    set_interior_transmission(const InteriorTransmission transmission)
    {
      AssertThrow(transmission == InteriorTransmission::state ||
                    transmission == InteriorTransmission::flux,
                  dealii::ExcMessage("Unknown interior transmission."));
      interior_transmission = transmission;
    }

    InteriorTransmission
    get_interior_transmission() const
    {
      return interior_transmission;
    }

    void
    set_numerical_flux(const NumericalFluxType flux_type)
    {
      numerical_flux_type = flux_type;
    }

    NumericalFluxType
    get_numerical_flux() const
    {
      return numerical_flux_type;
    }

  private:
    // Make the copy-on-write decision collectively: distributed matrix
    // reinitialization and updates must follow the same path on every rank.
    bool
    state_jacobian_matrix_has_retained_owners() const
    {
      const unsigned int local_has_retained_owners =
        state_jacobian_matrix_.use_count() > 1 ? 1u : 0u;
      return Utilities::MPI::max(local_has_retained_owners,
                                 mpi_communicator_) != 0;
    }

    // Keep derivative-matrix copy-on-write decisions consistent across ranks,
    // including when only a subset locally retains the previous version.
    bool
    derivative_jacobian_matrix_has_retained_owners() const
    {
      const unsigned int local_has_retained_owners =
        derivative_jacobian_matrix_.use_count() > 1 ? 1u : 0u;
      return Utilities::MPI::max(local_has_retained_owners,
                                 mpi_communicator_) != 0;
    }

    void
    finalize_parameter_initialization();

    using VertexKey = unsigned int;
    using FaceKey   = std::pair<CellId, unsigned int>;

    // -----------------------------------------------------------------------
    // Parallel infrastructure
    // -----------------------------------------------------------------------
    MPI_Comm            mpi_communicator_;
    const unsigned int  n_mpi_processes;
    const unsigned int  this_mpi_process;
    ConditionalOStream  pcout;
    mutable TimerOutput computing_timer;
    SolverControl       direct_solver_control;

    bool                   use_componentwise_tolerances     = false;
    double                 area_absolute_tolerance_fraction = 1e-3;
    double                 velocity_absolute_tolerance      = 1e-4;
    double                 capacitor_absolute_tolerance     = 1.0;
    bool                   write_flow_regime_diagnostics    = false;
    double                 mach_warning_threshold           = 0.8;
    internal::TableOutput  flow_regime_log;
    std::set<unsigned int> mach_warning_active;


    // -----------------------------------------------------------------------
    // Physical parameters
    // -----------------------------------------------------------------------
    std::map<FaceKey, FaceTraceDof> face_dof_map;

    struct InteriorFace
    {
      typename DoFHandler<dim, spacedim>::active_cell_iterator cell, neighbor;
      unsigned int face_no, neighbor_face_no;
      FaceTraceDof trace;
      FaceTraceDof cell_trace, neighbor_trace;
    };

    // Rebuilt with face_dof_map after DoF distribution. Keep the first-owned-
    // cell traversal and canonical trace-row ownership of uncached assembly.
    std::vector<InteriorFace> interior_faces;

    // VertexKey
    // face_key(const typename DoFHandler<dim, spacedim>::active_cell_iterator
    // &cell,
    //          const unsigned int face_no) const;

    std::string wall_exchange_momentum = "zero_axial_momentum";

    void
    assemble_wall_exchange(double                           time,
                           const VectorType                &state,
                           const WallExchangeProvider      &exchange,
                           VectorType                      *destination,
                           const WallExchangeBasisProvider &exchange_basis,
                           const WallExchangeEntryVisitor  &native,
                           const WallExchangeEntryVisitor  &coupled) const;

    double minimum_positive_area_ = 1e-10;

    void
    validate_minimum_positive_area() const;

    std::string terminal_parameter_source = "VTK";
    std::string terminal_parameters_csv_file;
    std::string terminal_connections_csv_file;
    double      default_terminal_r1    = 0.0;
    double      default_terminal_r2    = 1e8;
    double      default_terminal_c     = 0.0;
    double      default_terminal_p_out = 0.0;

    ParsedTools::Constants par;
    // Parameter entries refer to stable map values. These references avoid
    // string lookups and automatically observe subsequent parameter reloads.
    const double &density                = par["rho"];
    const double &viscosity              = par["mu"];
    const double &friction_profile       = par["xi"];
    const double &reflection_coefficient = par["Rt"];

    AffineConstraints<double> constraints_;
    double                    current_dt  = 0.0;
    double                    last_rcr_dt = 0.0;

    // -----------------------------------------------------------------------
    // Vessel / RCR physics (read from VTK)
    //
    // These maps are keyed by vessel id and boundary id, hold a handful of
    // doubles each, and are replicated on every rank: the pressure law of a
    // vessel is needed wherever one of its cells is locally relevant, and the
    // arc-length bounds entering compute_a_d_local() are a property of the
    // vessel as a whole rather than of the locally stored part of it.
    // -----------------------------------------------------------------------
    struct VesselPhysicalProperties : VesselProperties
    {
      // E and wall thickness are fixed until network data is rebuilt.
      double beta_p = 0.0;
    };
    std::map<unsigned int, VesselPhysicalProperties> vessel_map;

    ExternalPressureProvider external_pressure_provider;

    std::map<unsigned int, RCRPhysics> rcr_map;
    std::set<types::boundary_id>       sealed_terminal_ids;
    bool                               in_memory_physics   = false;
    bool                               loading_checkpoint_ = false;
    std::vector<TerminalConnection>    input_terminal_connections;
    // Coarse-mesh incidence, replicated before partitioning; output owners
    // need labels even when the terminal itself belongs to another rank.
    std::map<unsigned int, std::set<types::boundary_id>> vessel_terminals;

    std::map<types::boundary_id, RCRPhysics>
    read_terminal_parameters(
      const std::set<types::boundary_id> &terminal_ids) const;

    std::map<unsigned int, unsigned int> vid_to_rcr_vertex; // key = vessel id
    std::map<types::boundary_id, double> terminal_Pc_storage;
    std::set<types::boundary_id>         terminal_boundary_ids;

    // Global arc-length extent [s_min, s_max] of every vessel, obtained by
    // reducing the locally stored cell centres over the communicator.
    std::map<unsigned int, std::pair<double, double>> vessel_s_bounds;

    // Dense views of vessel_map and vessel_s_bounds, indexed by vessel id and
    // rebuilt by build_global_vessel_data(). The vessel pointers refer to the
    // map nodes, so later edits of vessel properties remain visible; adding or
    // removing vessels requires setup_system().
    std::vector<const VesselPhysicalProperties *> vessel_table_;
    std::vector<std::pair<double, double>>        arc_bounds_table_;
    std::vector<bool>                             has_arc_bounds_;

    const VesselPhysicalProperties &
    vessel_data(const unsigned int vid) const
    {
      if (vid < vessel_table_.size() && vessel_table_[vid] != nullptr)
        return *vessel_table_[vid];
      return vessel_map.at(vid);
    }

    const std::pair<double, double> &
    vessel_arc_bounds(const unsigned int vid) const
    {
      if (vid < has_arc_bounds_.size() && has_arc_bounds_[vid])
        return arc_bounds_table_[vid];
      return vessel_s_bounds.at(vid);
    }

    void
    build_vessel_tables();

    // Reference-cell data shared by all cells with the same active FE index,
    // built by build_assembly_tables() after the FE collection is set up.
    struct EndShapeValues
    {
      // Nonzero contributions (local DoF, shape value) to the cell area and
      // velocity at the cell end of each face, in local DoF order.
      std::array<std::vector<std::pair<unsigned int, double>>, 2> area;
      std::array<std::vector<std::pair<unsigned int, double>>, 2> velocity;
      // Component of each local DoF.
      std::vector<unsigned int> component;
      // Value and reference-coordinate derivative of each local DoF's own
      // component at the cell quadrature points, indexed [i * n_q + q].
      std::vector<double> value;
      std::vector<double> derivative;
    };
    // Cell Gauss quadrature on the reference interval [0, 1].
    std::vector<double> cell_quadrature_points_;
    std::vector<double> cell_quadrature_weights_;

    // True if every component of the RHS expression is the literal 0.
    bool
                                rhs_is_zero() const;
    std::vector<EndShapeValues> end_shape_values_;
    // Local indices of (A_hat, U_hat) on each face in fe_collection_[0].
    std::array<std::pair<unsigned int, unsigned int>, 2> trace_dof_on_face_;

    void
    build_assembly_tables();

    // Cell area and velocity at the end of face face_no, from the cell's
    // local DoF values.
    std::pair<double, double>
    cell_end_values(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const unsigned int                                              face_no,
      const double *local_values) const
    {
      const auto &table = end_shape_values_[cell->active_fe_index()];
      double      area = 0.0, velocity = 0.0;
      for (const auto &[i, phi] : table.area[face_no])
        area += local_values[i] * phi;
      for (const auto &[i, phi] : table.velocity[face_no])
        velocity += local_values[i] * phi;
      return {area, velocity};
    }

    // Raw VTK cell/point data arrays, indexed by the serial cell/vertex
    // numbering of the file and read on the group masters only.
    Vector<double> cell_vessel_ids, cell_a0, cell_r_d, cell_a_d, cell_E;
    Vector<double> cell_h_wall, cell_p_d, cell_p0, cell_L;
    Vector<double> cell_r_in, cell_r_out, cell_viscosity;
    Vector<double> point_boundary_id, point_R1, point_R2, point_C, point_P_out;

    // Fill vessel_map, rcr_map, terminal_boundary_ids and vessel_s_bounds so
    // that they describe the whole network on every rank.
    void
    build_global_vessel_data();

    void
    partition_vessels(Triangulation<dim, spacedim> &mesh) const;

    // Insert `PETSc options` into the PETSc options database.
    void
    apply_petsc_options() const;

#ifdef DEAL_II_WITH_METIS
    std::string mesh_partitioning = "graph";
#else
    std::string mesh_partitioning = "zorder";
#endif
    unsigned int partition_junction_weight = 4;
    unsigned int partition_terminal_weight = 1;
    double       partition_imbalance       = 0.03;
    // Ask METIS for connected parts when the vessel graph is connected.
    bool partition_contiguous = true;

    // Extra PETSc options database entries, e.g. MUMPS ICNTL settings.
    std::string petsc_options;


    // -----------------------------------------------------------------------
    // Mesh and FE space
    //
    // Components 0,1: cell A,U; components 2,3: face traces A_hat,U_hat.
    // Component 4: DG0 capacitor pressure on RCR terminal cells, FE_Nothing
    // elsewhere. All state and matrix indices are native DoFHandler indices.
    // -----------------------------------------------------------------------
    Compatibility::FullyDistributedTriangulation<dim, spacedim> triangulation_;
    DoFHandler<dim, spacedim>                                   dof_handler_;
    dealii::hp::FECollection<dim, spacedim>                     fe_collection_;

    types::global_dof_index n_total_dofs = 0;

    // -----------------------------------------------------------------------
    // Index sets
    //
    // cell_dofs_owned and trace_dofs_owned come from DoFTools::extract_dofs()
    // with a ComponentMask, and hence identify the differential and the
    // algebraic rows of the DAE irrespective of any renumbering.
    // -----------------------------------------------------------------------
    IndexSet locally_owned_dofs_;
    IndexSet locally_relevant_dofs_;
    IndexSet cell_dofs_owned;  // components 0,1 : differential rows
    IndexSet trace_dofs_owned; // components 2,3 : algebraic rows
    IndexSet rcr_dofs_owned;   // capacitor rows owned by this rank
    IndexSet differential_dofs_;
    IndexSet algebraic_dofs_;
    std::array<IndexSet, 5> component_dofs_;

    // -----------------------------------------------------------------------
    // Trace continuity
    //
    // Each cell carries its own (A_hat, U_hat) at every face.  On an ordinary
    // interior face the two sides are tied together: the canonical side is
    // registered in face_dof_map and carries the Riemann equation, while the
    // opposite side is slaved by the algebraic rows
    //     A_hat_dup - A_hat_canon = 0 ,   U_hat_dup - U_hat_canon = 0 .
    // Flux transmission instead matches AU and U^2/2 + P/rho, divided by
    // a fixed reference wave speed. Each half-face then retains its own trace.
    // Junction and boundary half-faces are each their own canonical owner and
    // are untouched by this mechanism.
    //
    // A pair is stored on the rank owning the duplicate side, which is the rank
    // that owns the two rows; the canonical indices are read from the ghosted
    // solution.
    // -----------------------------------------------------------------------
    struct TraceContinuityPair
    {
      types::global_dof_index a_dup, u_dup;     // slaved (duplicate) side
      types::global_dof_index a_canon, u_canon; // master (canonical) side
      typename DoFHandler<dim, spacedim>::active_cell_iterator duplicate_cell,
        canonical_cell;
      unsigned int duplicate_face_no, canonical_face_no;
    };
    std::vector<TraceContinuityPair> trace_continuity_pairs;

    // Return the two global trace DoFs (component 2 -> A_hat, component 3 ->
    // U_hat) with support on local face `f`, given a cell's local dof indices.
    // In 1-D, FE_DGQ(1) has exactly one such DoF per component per face.
    std::pair<types::global_dof_index, types::global_dof_index>
    face_trace_dofs(const std::vector<types::global_dof_index> &ldofs,
                    const unsigned int                          f) const
    {
      AssertIndexRange(f, trace_dof_on_face_.size());
      const auto [a, u] = trace_dof_on_face_[f];
      return {a == numbers::invalid_unsigned_int ? numbers::invalid_dof_index :
                                                   ldofs[a],
              u == numbers::invalid_unsigned_int ? numbers::invalid_dof_index :
                                                   ldofs[u]};
    }

    // -----------------------------------------------------------------------
    // Capacitor pressures as differential DAE unknowns, one per RCR terminal
    // with C > 0.
    //
    // The boundary-id map identifies component-4 DoFs for terminal closures
    // and distant resistor links. Ownership is inherited from DoFHandler.
    // -----------------------------------------------------------------------
    std::map<types::boundary_id, types::global_dof_index> rcr_pc_dof;
    types::global_dof_index                               n_rcr_dofs = 0;

    void
    build_rcr_dof_map();

    void
    assemble_rcr_capacitor_equations(const VectorType    &y,
                                     const VectorType    &ydot,
                                     std::vector<double> &F,
                                     const double         t);

    // A resistor graph between terminal compartments. A terminal with C>0
    // exposes Pc; a terminal with C=0 exposes its physical trace pressure.
    // The CSV supplies one undirected edge per pair, in Pa s/m^3.
    std::map<types::boundary_id,
             std::vector<std::pair<types::boundary_id, double>>>
      terminal_links;

    struct TerminalPort
    {
      types::global_dof_index area, velocity;
      unsigned int            vessel;
      double                  reference_area;
      int                     outward_sign;
      Point<spacedim>         point;
      CellId                  cell_id;

      template <class Archive>
      void
      serialize(Archive &archive, const unsigned int)
      {
        archive &area &velocity &vessel &reference_area &outward_sign &point
          &cell_id;
      }
    };
    std::map<types::boundary_id, TerminalPort> terminal_ports;

    // Per entry of boundary_faces: which closure applies and the terminal data
    // it needs, resolved once by build_boundary_face_table() at the end of
    // setup_system(). Pointers refer to map nodes, so edits of terminal
    // values stay visible; changing which terminals exist requires
    // setup_system().
    enum class BoundaryClosure
    {
      dirichlet,
      inflow,
      sealed,
      linked,
      rcr,
      reflection
    };
    struct BoundaryFaceInfo
    {
      BoundaryClosure     closure;
      types::boundary_id  boundary_id;
      bool                linked;     // has terminal links
      bool                rcr_active; // RCR outlet with R1 > 0 or R2 > 0
      const RCRPhysics   *rcr                                         = nullptr;
      const TerminalPort *port                                        = nullptr;
      const std::vector<std::pair<types::boundary_id, double>> *links = nullptr;
      types::global_dof_index pc_dof = numbers::invalid_dof_index;
    };
    std::vector<BoundaryFaceInfo> boundary_face_table_;

    void
    build_boundary_face_table();

    void
    setup_terminal_connections();
    void
    build_terminal_connection_sparsity(DynamicSparsityPattern &dsp);
    types::global_dof_index
    terminal_pressure_dof(types::boundary_id bid) const;
    double
    terminal_pressure_derivative(types::boundary_id bid,
                                 const VectorType  &y) const;
    std::map<types::boundary_id, double>
    terminal_external_pressures(
      double                          t,
      const ExternalPressureProvider *provider = nullptr) const;
    double
    terminal_pressure(
      types::boundary_id                          bid,
      const VectorType                           &y,
      const std::map<types::boundary_id, double> &external_pressures) const;

    void
    assemble_jacobian_rcr_capacitor_block(
      const VectorType &y,
      const bool        include_invariant_terms = true);

    // -----------------------------------------------------------------------
    // Junction detection
    //
    // A junction is a mesh vertex touched by two or more cells having different
    // vessel ids.  all_junction_faces holds (CellId, local_face_no) for every
    // half-face ending at a junction vertex, and is used to skip those faces in
    // the ordinary boundary-condition assembly so that they are handled
    // exclusively by assemble_trace_junction_equations().
    //
    // Detection runs over the locally relevant cells.  Since the ghost layer is
    // vertex-adjacent, a rank incident to a junction sees all of its
    // half-faces, and the list of junctions it builds is complete for every row
    // it owns.
    // -----------------------------------------------------------------------
    struct JunctionHalfFace
    {
      typename DoFHandler<dim, spacedim>::active_cell_iterator cell;
      unsigned int                                             face_no;
      int orientation; // ±1
    };

    struct JunctionInfo
    {
      Point<spacedim>               location;
      std::vector<JunctionHalfFace> half_faces; // one entry per incident vessel

      unsigned int
      n_vessels() const
      {
        return static_cast<unsigned int>(half_faces.size());
      }
    };

    std::vector<JunctionInfo>                 junctions;
    std::set<std::pair<CellId, unsigned int>> all_junction_faces;

    // ----------------------------------------------------------------------
    // If true, a valence-2 node joining two different vessel ids is demoted to
    // an ordinary interior face: it then carries a single trace pair, exactly
    // like an inflow, outflow or interior face, with the far side slaved by the
    // continuity rows.
    //
    // PHYSICS GATE: this is equivalent to the K=2 junction equations only when
    // both vessels share the same pressure law p(A).  If they differ, forcing
    // A_hat_L = A_hat_R satisfies mass conservation but violates total-pressure
    // continuity  p_L(A) + rho/2 U^2 = p_R(A) + rho/2 U^2.  detect_junctions()
    // checks this and refuses to demote, with a warning, when the laws differ.
    // ----------------------------------------------------------------------
    std::string wall_model        = "Square root";
    bool        viscoelastic_wall = false;
    double
    compute_invariant(const double       A,
                      const unsigned int vid,
                      const double       reference_area) const
    {
      return 4. * (compute_wave_speed(A, vid, reference_area) -
                   compute_wave_speed(reference_area, vid, reference_area));
    }

    double
    compute_invariant_derivative(const double       A,
                                 const unsigned int vid,
                                 const double       reference_area) const
    {
      return compute_wave_speed(A, vid, reference_area) / A;
    }

    bool unify_two_way_junctions = false;

    // Do the two vessels share an identical pressure law?
    bool
    two_way_pressure_laws_match(const unsigned int vid_a,
                                const unsigned int vid_b) const
    {
      if (!vessel_map.count(vid_a) || !vessel_map.count(vid_b))
        return false;
      const auto &A  = vessel_map.at(vid_a);
      const auto &B  = vessel_map.at(vid_b);
      const auto  eq = [](const double x, const double y) {
        return std::abs(x - y) <=
               1e-10 * std::max(1.0, std::max(std::abs(x), std::abs(y)));
      };
      return eq(A.a0, B.a0) && eq(A.a_d, B.a_d) && eq(A.E, B.E) &&
             eq(A.h_wall, B.h_wall) && eq(A.p0, B.p0) && eq(A.p_d, B.p_d) &&
             eq(A.r_in, B.r_in) && eq(A.r_out, B.r_out);
    }

    // -----------------------------------------------------------------------
    // Linear algebra
    // -----------------------------------------------------------------------
    MatrixType jacobian_matrix;
    // Block assembly writes through this sink (into jacobian_matrix unless
    // assemble_jacobian_into() routes it elsewhere).
    JacobianSink                jacobian_sink_{jacobian_matrix};
    std::shared_ptr<MatrixType> state_jacobian_matrix_ =
      std::make_shared<MatrixType>();
    // Fixed state-mode trace constraints on the current mesh/DoF ownership.
    MatrixType state_trace_continuity_matrix_;
    // Boundary, junction and capacitor derivatives that are independent of
    // the current flow state, stored with only their reduced global pattern.
    MatrixType                  invariant_state_jacobian_matrix_;
    std::shared_ptr<MatrixType> derivative_jacobian_matrix_ =
      std::make_shared<MatrixType>();
    bool       derivative_jacobian_is_current_ = false;
    MatrixType linear_system_matrix;
    bool       linear_system_matrix_is_initialized_ = false;

    // The direct solver is the one object with no common alias in the LA
    // namespace: PETSc reaches MUMPS through SparseDirectMUMPS, Trilinos
    // reaches Amesos through SolverDirect.  Both are constructed from a
    // SolverControl and solve through solve(A, x, b), so only the declaration
    // differs.

#ifdef METRIC_FLOW_X_WITH_PETSC
#  ifdef DEAL_II_PETSC_WITH_MUMPS
    std::unique_ptr<PETScWrappers::SparseDirectMUMPS> direct_solver;
#  else
    std::unique_ptr<PETScWrappers::PreconditionLU> direct_lu;
#  endif
#else
    std::unique_ptr<dealii::TrilinosWrappers::SolverDirect> direct_solver;
#endif

    // The PETSc wrapper owns a configurable PC. Parallel defaults overlap
    // neighboring DAE rows; local ILU shifts leave the operator unchanged.
#ifdef METRIC_FLOW_X_WITH_PETSC
    using IterativePreconditioner = PETScWrappers::PreconditionBlockJacobi;
#else
    using IterativePreconditioner = LA::MPI::PreconditionILU;
#endif
    std::unique_ptr<IterativePreconditioner> ilu_preconditioner;

    void
    initialize_iterative_preconditioner(IterativePreconditioner &preconditioner,
                                        const MatrixType        &matrix) const;


    // Only cell components (0,1) enter this fixed sparse block. Capacitor
    // mass terms are handled separately.
    MatrixType cell_mass_matrix_;
    // Non-null only while a coherent initial pair is being prepared.
    std::unique_ptr<MatrixType> initial_cell_mass_inverse_;

    VectorType solution;
    VectorType solution_dot;
    VectorType pressure_;
    VectorType theoretical_peak;

    // -----------------------------------------------------------------------
    // The state uses the DoFHandler numbering, including terminal pressures.
    // Import both the geometric ghost layer and distant terminal-link values.
    // -----------------------------------------------------------------------
    mutable VectorType y_relevant;
    mutable VectorType residual_F;
    // M * ydot in assemble_residual(), kept to avoid one allocation per call.
    VectorType mass_action_;

    void
    update_ghosted_vectors(const VectorType &y) const;

    // -----------------------------------------------------------------------
    // User parameters
    // -----------------------------------------------------------------------
    unsigned int fe_degree                          = 1;
    std::string  constants                          = "1.0";
    std::string  initial_state_source               = "rest";
    std::string  initial_condition_policy           = "native";
    double       initial_consistency_tolerance      = 0.01;
    unsigned int initial_consistency_max_iterations = 30;
    bool         check_initial_jacobian             = false;

    bool         write_solution_output    = true;
    std::string  output_filename          = "solution";
    bool         use_direct_solver        = true;
    bool         condense_cell_unknowns   = false; // PETSc MUMPS only
    bool         reduce_to_junction_heads = false; // with condensation
    bool         use_junction_mesh        = true;
    bool         use_riemann_invariants   = true;
    unsigned int n_refinement_cycles      = 1;
    unsigned int n_global_refinements     = 5;
    std::string  vtk_file_path            = "mesh.vtk";
    std::string  output_directory         = "";
    unsigned int verbosity                = 0;
    std::string  outlet_type;
    double       theta    = 0.5;
    double       theta_bd = 0.5;
    double gamma = 1; // 0.5*gamma*(U^2) term in total pressure continuity at
                      // junctions chnage only for 56 arteries <= 0.8
    double time = 0.0;
    // Positive values throttle file output; zero writes every IDA callback.
    double time_interval = 0.0;

    NumericalFluxType    numerical_flux_type     = NumericalFluxType::HLL;
    std::string          numerical_flux_type_str = "HLL";
    InteriorTransmission interior_transmission   = InteriorTransmission::state;
    std::string          interior_transmission_str = "state";

    SUNDIALS::IDA<VectorType>::AdditionalData ida_parameters;

    double
    prescribed_inflow(double t);

    ParsedTools::Function<spacedim> rhs_function;
    ParsedTools::Function<spacedim> exact_solution;
    ParsedTools::Function<1>        inflow_function;
    InflowSeries                    inflow_series;
    std::string                     inflow_csv_file;
    double                          inflow_csv_period = 0.;
    std::string                     output_terminal_csv_file;
    std::string output_network_terminals_csv_file  = "network_terminals.csv";
    std::string output_mass_conservation_csv_file  = "mass_conservation.csv";
    std::string output_ida_statistics_csv_file     = "ida_statistics.csv";
    std::string output_ida_step_history_csv_file   = "ida_step_history.csv";
    std::string output_ida_internal_steps_csv_file = "ida_internal_steps.csv";
    std::string output_scaling_timings_csv_file    = "scaling_timings.csv";
    std::string output_flow_regime_csv_file        = "flow_regime.csv";
    internal::TableOutput csv_terminal;

    // -----------------------------------------------------------------------
    // Midpoint probes are evaluated by their unique owning ranks and gathered
    // into one ordered CSV on rank zero. An empty filename disables probes;
    // an empty ID list selects all vessels.
    // -----------------------------------------------------------------------
    internal::TableOutput     csv_vessel;
    std::string               output_vessel_csv_file = "vessel_probes.csv";
    std::vector<unsigned int> vessel_probe_ids;
    // (vessel id, cell containing the vessel's arc-length midpoint, reference
    // coordinate of the midpoint inside that cell).
    std::vector<
      std::tuple<unsigned int,
                 typename DoFHandler<dim, spacedim>::active_cell_iterator,
                 double>>
      probe_targets;

    // mass_conservation.csv state (rank 0 writes the file; every rank keeps
    // the running values because the reductions are collective).
    mutable internal::TableOutput mass_log;
    mutable double                mass_prev_volume = 0.0;
    mutable double                mass_prev_t      = 0.0;
    mutable double                mass_flow_scale  = 0.0;
    mutable bool                  mass_initialized = false;

    // ida_statistics.csv state: bdf_steps[k] = accepted steps at BDF order k
    // (k = 1..5), exact with per-step polling, grouped by output otherwise.
    std::array<long int, 6> bdf_steps{};
    long int                bdf_prev_nst = 0;

    // ida_step_history.csv state: cumulative counters seen at the previous
    // output, so each record can store the per-interval differences.
    std::vector<IDAOutputRecord>          ida_history;
    internal::TableOutput                 ida_history_log;
    long int                              prev_nni                  = 0;
    long int                              prev_ncfn                 = 0;
    long int                              prev_netf                 = 0;
    long int                              prev_nre                  = 0;
    long int                              prev_nls                  = 0;
    bool                                  print_statistics          = true;
    bool                                  statistics_header_written = false;
    IDAOutputRecord                       previous_console_statistics;
    std::chrono::steady_clock::time_point statistics_start;
    long int                              ida_jacobian_evaluations = 0;
    long int                              ida_linear_solves        = 0;
    long int                              ida_linear_iterations    = 0;
    double accepted_h_min = std::numeric_limits<double>::infinity();
    double accepted_h_max = 0.;
    internal::TableOutput ida_internal_log;
    long int              is_prev_nst   = 0;
    long int              is_prev_nni   = 0;
    long int              is_prev_ncfn  = 0;
    long int              is_prev_netf  = 0;
    long int              is_prev_nls   = 0;
    double                is_t_accepted = 0.0;

    bool accepted_step_extrema_complete = true;

    // -----------------------------------------------------------------------
    // Internal helpers — geometry
    // -----------------------------------------------------------------------
    bool
    is_terminal_boundary(const types::boundary_id bid) const
    {
      return terminal_boundary_ids.count(bid) > 0;
    }

    bool
    is_junction_face(const CellId &cid, const unsigned int f) const
    {
      return all_junction_faces.count(std::make_pair(cid, f)) > 0;
    }

    Tensor<1, spacedim>
    compute_directional_vector(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell)
      const
    {
      return (cell->vertex(1) - cell->vertex(0)) /
             cell->vertex(1).distance(cell->vertex(0));
    }

    double
    compute_tangent_normal_product(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const Tensor<1, spacedim> &normal) const
    {
      return compute_directional_vector(cell) * normal;
    }

    double
    compute_interior_tangent_normal_product(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const Tensor<1, spacedim> &normal) const
    {
      const auto direction = compute_directional_vector(cell);
      if constexpr (spacedim == 3)
        // Preserve the original contraction order: a normal's last-bit change
        // can be amplified by cancellation in the trace Jacobian.
        return std::fma(direction[2],
                        normal[2],
                        std::fma(direction[0],
                                 normal[0],
                                 direction[1] * normal[1]));
      else
        return direction * normal;
    }

    // -----------------------------------------------------------------------
    // Internal helpers — physics / constitutive law
    // -----------------------------------------------------------------------

    // Local diastolic cross-sectional area at a point x of a cell, obtained by
    // interpolating the radius linearly in arc length between the inlet radius
    // r_in and the outlet radius r_out of the parent vessel.  The arc-length
    // bounds are the global ones, so the value does not depend on the
    // partitioning.
    //
    // The pressure law is evaluated pointwise with this a_d(x): the momentum
    // equation is written for U with flux U^2/2 + p(A, a_d(x))/rho, so the
    // taper needs no extra source term as long as every evaluation of p --
    // volume quadrature points and both states of a face flux -- uses a_d at
    // the point where p is evaluated.
    //
    // If r_in == r_out == 0 (no taper data), fall back to the vessel-level a_d.
    double
    compute_a_d_at_point(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const Point<spacedim>                                          &x) const
    {
      const unsigned int vid = cell->material_id();
      const auto        &vpp = vessel_data(vid);

      if (vpp.r_in <= 0.0 || vpp.r_out <= 0.0)
        return vpp.a_d;

      const auto &[s_min, s_max] = vessel_arc_bounds(vid);

      const Tensor<1, spacedim> d_hat = compute_directional_vector(cell);

      const double s = x * d_hat;

      // Clamp so that round-off at the vessel ends cannot extrapolate.
      const double xi_geometry =
        (s_max - s_min > 1e-14) ?
          std::clamp((s - s_min) / (s_max - s_min), 0.0, 1.0) :
          0.5;

      const double r = vpp.r_in + xi_geometry * (vpp.r_out - vpp.r_in);

      return numbers::PI * r * r;
    }

    // Physical location of the support point of local DoF i (the FE is
    // nodal, and the 1-D cells are straight segments).
    Point<spacedim>
    support_point(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const unsigned int                                              i) const
    {
      const double xi = cell->get_fe().unit_support_point(i)[0];
      return cell->vertex(0) + xi * (cell->vertex(1) - cell->vertex(0));
    }

    // a_d at the cell centroid.  Only meant for point probes at the cell
    // midpoint; residuals and Jacobians use compute_a_d_at_point().
    double
    compute_a_d_local(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell)
      const
    {
      return compute_a_d_at_point(cell, cell->center());
    }

    double
    compute_a_d_at_face(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const unsigned int face_no) const
    {
      return compute_a_d_at_point(cell, cell->vertex(face_no));
    }

    double
    compute_beta_p(const double E, const double h_wall) const
    {
      return (4.0 * std::sqrt(numbers::PI) / 3.0) * E * h_wall;
    }

    // ---- Physics helpers taking an explicit a_d_local
    // ------------------------

    double
    compute_pressure_value(const double       A,
                           const unsigned int vid,
                           const double       a_d_local) const
    {
      // This is the vessel tube/transmural law supplied by the network data.
      // The physical pressure used by assembly is this value plus the
      // prescribed external pressure, through compute_physical_pressure().
      const auto  &vpp  = vessel_data(vid);
      const double beta = vpp.beta_p;
      return vpp.p0 + beta / a_d_local * (std::sqrt(A) - std::sqrt(a_d_local)) +
             vpp.p_d;
    }

    double
    compute_pressure_derivative(const double       A,
                                const unsigned int vid,
                                const double       a_d_local) const
    {
      const auto  &vpp    = vessel_data(vid);
      const double beta_p = vpp.beta_p;
      return beta_p / (2.0 * a_d_local * std::sqrt(std::max(A, 1e-30)));
    }

    double
    compute_wave_speed(const double       A,
                       const unsigned int vid,
                       const double       a_d_local) const
    {
      const double A_safe = std::max(A, minimum_positive_area_);
      return std::sqrt(A_safe / density *
                       compute_pressure_derivative(A_safe, vid, a_d_local));
    }

    double
    compute_wave_speed_derivative(const double       A,
                                  const unsigned int vid,
                                  const double       a_d_local) const
    {
      const double A_safe = std::max(A, minimum_positive_area_);
      // The square-root tube law gives c(A) proportional to A^(1/4).
      return compute_wave_speed(A_safe, vid, a_d_local) * 0.5 / (2.0 * A_safe);
    }

    // ---- Cell-iterator wrappers (compute a_d_local internally)
    // ---------------

    double
    compute_pressure_value(
      const double                                                    A,
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell)
      const
    {
      return compute_pressure_value(A,
                                    cell->material_id(),
                                    compute_a_d_local(cell));
    }

    double
    compute_pressure_derivative(
      const double                                                    A,
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell)
      const
    {
      return compute_pressure_derivative(A,
                                         cell->material_id(),
                                         compute_a_d_local(cell));
    }

    double
    compute_wave_speed(
      const double                                                    A,
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell)
      const
    {
      return compute_wave_speed(A,
                                cell->material_id(),
                                compute_a_d_local(cell));
    }

    double
    compute_wave_speed_derivative(
      const double                                                    A,
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell)
      const
    {
      return compute_wave_speed_derivative(A,
                                           cell->material_id(),
                                           compute_a_d_local(cell));
    }

    // ---- Wrappers for call sites that only have a vessel id
    // ------------------

    double
    compute_pressure_value(const double A, const unsigned int vid) const
    {
      return compute_pressure_value(A, vid, vessel_data(vid).a_d);
    }

    double
    compute_physical_pressure(const double           A,
                              const unsigned int     vid,
                              const double           a_d_local,
                              const double           t,
                              const Point<spacedim> &point,
                              const CellId           cell_id = CellId()) const
    {
      const PressureEvaluationPoint evaluation{t, point, vid, cell_id};
      return compute_pressure_value(A, vid, a_d_local) +
             external_pressure(evaluation);
    }

    double
    external_pressure(const PressureEvaluationPoint        &evaluation,
                      const ExternalPressureProvider *const provider) const
    {
      return provider != nullptr ? (*provider)(evaluation) :
                                   external_pressure(evaluation);
    }

    void
    compute_pressure_impl(const VectorType               &y,
                          VectorType                     &pressure_vec,
                          const double                    t,
                          const ExternalPressureProvider *provider) const;

    double
    compute_pressure_derivative(const double A, const unsigned int vid) const
    {
      return compute_pressure_derivative(A, vid, vessel_data(vid).a_d);
    }

    double
    compute_wave_speed(const double A, const unsigned int vid) const
    {
      return compute_wave_speed(A, vid, vessel_data(vid).a_d);
    }

    double
    compute_wave_speed_derivative(const double A, const unsigned int vid) const
    {
      return compute_wave_speed_derivative(A, vid, vessel_data(vid).a_d);
    }

    // -----------------------------------------------------------------------
    // Internal helpers — face-trace access
    // -----------------------------------------------------------------------

    // Canonical key of a face.  For interior faces the cell with the
    // lexicographically smaller CellId owns the key.  CellId comparison is
    // partitioning independent, so all ranks agree on the canonical side of a
    // face straddling a subdomain boundary.
    std::pair<CellId, unsigned int>
    canonical_face_key(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const unsigned int face_no) const;

    // Read (A_hat, U_hat) from a ghosted vector.
    void
    get_face_trace(
      const VectorType                                               &y,
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const unsigned int                                              face_no,
      double                                                         &A_hat,
      double &U_hat) const;

    struct NumericalAreaFluxState
    {
      double       bn;
      double       area_cell;
      double       velocity_cell;
      double       area_trace;
      double       velocity_trace;
      unsigned int vessel_id;
      double       a_d;
    };

    NumericalAreaFluxState
    get_numerical_area_flux_state(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const unsigned int                                              face_no,
      const VectorType                                               &y) const;

    double
    numerical_area_flux(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const unsigned int                                              face_no,
      const VectorType                                               &y) const;

    double
    numerical_area_flux_derivative(
      const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
      const unsigned int                                              face_no,
      const VectorType                                               &y,
      double                                                          dA_cell,
      double                                                          dU_cell,
      double                                                          dA_trace,
      double dU_trace) const;

    // -----------------------------------------------------------------------
    // Internal helpers — physical fluxes (scalar projections)
    // -----------------------------------------------------------------------

    double
    scalar_area_flux(const double bn, const double A, const double U) const
    {
      return A * U * bn;
    }

    double
    scalar_momentum_flux(const double bn,
                         const double U,
                         const double pressure,
                         const double rho) const
    {
      return (0.5 * U * U + pressure / rho) * bn;
    }

    // Linearised (Jacobian) versions
    double
    scalar_area_flux_jac(const double bn,
                         const double A,
                         const double U,
                         const double dA,
                         const double dU) const
    {
      return (A * dU + U * dA) * bn;
    }

    double
    scalar_momentum_flux_jac(const double bn,
                             const double c2_over_A, // 1/rho dp/dA = c^2/A
                             const double U,
                             const double dA,
                             const double dU) const
    {
      return (c2_over_A * dA + U * dU) * bn;
    }

    double
    compute_LF_penalty(const double       A_L,
                       const double       A_R,
                       const double       U_L,
                       const double       U_R,
                       const double       bn_L,
                       const double       bn_R,
                       const unsigned int vid_L,
                       const unsigned int vid_R,
                       const double       a_d_L,
                       const double       a_d_R) const
    {
      const double cL = compute_wave_speed(A_L, vid_L, a_d_L);
      const double cR = compute_wave_speed(A_R, vid_R, a_d_R);
      return std::max({std::abs((U_L - cL) * bn_L),
                       std::abs((U_L + cL) * bn_L),
                       std::abs((U_R - cR) * bn_R),
                       std::abs((U_R + cR) * bn_R)});
    }

    // -----------------------------------------------------------------------
    // Internal helpers — numerical fluxes
    // -----------------------------------------------------------------------

    std::array<double, 2>
    hll_flux(double       bn_L,
             double       bn_R,
             double       A_L,
             double       U_L,
             double       A_R,
             double       U_R,
             unsigned int vid_L,
             unsigned int vid_R,
             double       a_d_L,
             double       a_d_R,
             double       external_pressure_L,
             double       external_pressure_R) const;

    std::array<double, 2>
    hll_hdg_flux(double bn_L,
                 double /*bn_R*/,
                 double A_L,
                 double U_L,
                 double A_R,
                 double U_R,
                 unsigned int /*vid_L*/,
                 unsigned int vid_R,
                 double /*a_d_L*/,
                 double a_d_R,
                 double /*external_pressure_L*/,
                 double external_pressure_R) const;

    std::array<double, 2>
    lf_flux(double       bn_L,
            double       bn_R,
            double       A_L,
            double       U_L,
            double       A_R,
            double       U_R,
            unsigned int vid_L,
            unsigned int vid_R,
            double       a_d_L,
            double       a_d_R,
            double       external_pressure_L,
            double       external_pressure_R) const;

    std::array<double, 2>
    numerical_flux(double       bn_L,
                   double       bn_R,
                   double       A_L,
                   double       U_L,
                   double       A_R,
                   double       U_R,
                   unsigned int vid_L,
                   unsigned int vid_R,
                   double       a_d_L,
                   double       a_d_R,
                   double       external_pressure_L = 0.0,
                   double       external_pressure_R = 0.0) const
    {
      if (numerical_flux_type == NumericalFluxType::HLL)
        {
          return hll_flux(bn_L,
                          bn_R,
                          A_L,
                          U_L,
                          A_R,
                          U_R,
                          vid_L,
                          vid_R,
                          a_d_L,
                          a_d_R,
                          external_pressure_L,
                          external_pressure_R);
        }
      else if (numerical_flux_type == NumericalFluxType::HLL_HDG)
        {
          return hll_hdg_flux(bn_L,
                              bn_R,
                              A_L,
                              U_L,
                              A_R,
                              U_R,
                              vid_L,
                              vid_R,
                              a_d_L,
                              a_d_R,
                              external_pressure_L,
                              external_pressure_R);
        }
      else
        {
          return lf_flux(bn_L,
                         bn_R,
                         A_L,
                         U_L,
                         A_R,
                         U_R,
                         vid_L,
                         vid_R,
                         a_d_L,
                         a_d_R,
                         external_pressure_L,
                         external_pressure_R);
        }
    }

    std::array<double, 2>
    numerical_external_pressure_flux(double       bn_L,
                                     double       bn_R,
                                     double       A_L,
                                     double       U_L,
                                     double       A_R,
                                     double       U_R,
                                     unsigned int vid_L,
                                     unsigned int vid_R,
                                     double       a_d_L,
                                     double       a_d_R,
                                     double       external_pressure_L,
                                     double       external_pressure_R) const;

    std::array<double, 2>
    hll_flux_jac(double       bn_L,
                 double       bn_R,
                 double       A_L,
                 double       U_L,
                 double       A_R,
                 double       U_R,
                 double       dA_L,
                 double       dU_L,
                 double       dA_R,
                 double       dU_R,
                 unsigned int vid_L,
                 unsigned int vid_R,
                 const double a_d_L,
                 const double a_d_R) const;

    std::array<double, 2>
    hll_hdg_flux_jac(double bn_L,
                     double /*bn_R*/,
                     double A_L,
                     double U_L,
                     double A_R,
                     double U_R,
                     double dA_L,
                     double dU_L,
                     double dA_R,
                     double dU_R,
                     unsigned int /*vid_L*/,
                     unsigned int vid_R,
                     const double /*a_d_L*/,
                     const double a_d_R) const;

    std::array<double, 2>
    lf_flux_jac(double       bn_L,
                double       bn_R,
                double       A_L,
                double       U_L,
                double       A_R,
                double       U_R,
                double       dA_L,
                double       dU_L,
                double       dA_R,
                double       dU_R,
                unsigned int vid_L,
                unsigned int vid_R,
                const double a_d_L,
                const double a_d_R) const;

    std::array<double, 2>
    numerical_flux_jac(double       bn_L,
                       double       bn_R,
                       double       A_L,
                       double       U_L,
                       double       A_R,
                       double       U_R,
                       double       dA_L,
                       double       dU_L,
                       double       dA_R,
                       double       dU_R,
                       unsigned int vid_L,
                       unsigned int vid_R,
                       const double a_d_L,
                       const double a_d_R) const
    {
      if (numerical_flux_type == NumericalFluxType::HLL)
        {
          return hll_flux_jac(bn_L,
                              bn_R,
                              A_L,
                              U_L,
                              A_R,
                              U_R,
                              dA_L,
                              dU_L,
                              dA_R,
                              dU_R,
                              vid_L,
                              vid_R,
                              a_d_L,
                              a_d_R);
        }
      else if (numerical_flux_type == NumericalFluxType::HLL_HDG)
        {
          return hll_hdg_flux_jac(bn_L,
                                  bn_R,
                                  A_L,
                                  U_L,
                                  A_R,
                                  U_R,
                                  dA_L,
                                  dU_L,
                                  dA_R,
                                  dU_R,
                                  vid_L,
                                  vid_R,
                                  a_d_L,
                                  a_d_R);
        }
      else
        {
          return lf_flux_jac(bn_L,
                             bn_R,
                             A_L,
                             U_L,
                             A_R,
                             U_R,
                             dA_L,
                             dU_L,
                             dA_R,
                             dU_R,
                             vid_L,
                             vid_R,
                             a_d_L,
                             a_d_R);
        }
    }

    // -----------------------------------------------------------------------
    // Assembly sub-routines
    //
    // Each routine loops over the locally owned cells (or over the locally
    // relevant ones and guards on row ownership, where the coupling requires
    // it), reads from the ghosted vectors, and writes only rows it owns.  The
    // caller closes the write with a single compress().
    // -----------------------------------------------------------------------

    // Cell residuals: volume integrals plus flux through the face traces.
    void
    assemble_cell_residuals(const double                    t,
                            const VectorType               &y,
                            VectorType                     &F,
                            const ExternalPressureProvider *provider = nullptr,
                            const bool pressure_only                 = false);

    // Trace equations for interior faces (Riemann-invariant continuity).
    void
    assemble_trace_interior_equations(
      const double                    t,
      const VectorType               &y,
      VectorType                     &F,
      const ExternalPressureProvider *provider      = nullptr,
      const bool                      pressure_only = false);

    void
    assemble_trace_interior_equations(const VectorType &y, VectorType &F)
    {
      assemble_trace_interior_equations(time, y, F);
    }

    // Trace equations for boundary faces (inflow Q / RCR / reflection).
    void
    assemble_trace_boundary_equations(
      const double                    t,
      const VectorType               &y,
      VectorType                     &F,
      const ExternalPressureProvider *provider      = nullptr,
      const bool                      pressure_only = false);

    // Trace equations for junction faces (mass conservation, total-head
    // continuity, and Riemann compatibility per vessel).
    void
    assemble_trace_junction_equations(
      const double                    t,
      const VectorType               &y,
      VectorType                     &F,
      const ExternalPressureProvider *provider      = nullptr,
      const bool                      pressure_only = false);

    void
    assemble_trace_junction_equations(const VectorType &y, VectorType &F)
    {
      assemble_trace_junction_equations(time, y, F);
    }

    // Duplicate rows match A/U in state mode, or (Q,H)/c_ref in flux mode.
    void
    assemble_trace_continuity_equations(
      const double                    t,
      const VectorType               &y,
      VectorType                     &F,
      const ExternalPressureProvider *provider      = nullptr,
      const bool                      pressure_only = false);

    void
    assemble_trace_continuity_equations(const VectorType &y, VectorType &F)
    {
      assemble_trace_continuity_equations(time, y, F);
    }

    // Jacobian blocks
    void
    assemble_jacobian_cell_block(const double t, const VectorType &y);

    void
    assemble_jacobian_trace_interior_block(const VectorType &y);

    void
    assemble_jacobian_trace_boundary_block(
      const double      t,
      const VectorType &y,
      const bool        include_invariant_terms = true);

    void
    assemble_jacobian_trace_junction_block(
      const VectorType &y,
      const bool        include_invariant_terms = true);

    void
    assemble_jacobian_trace_continuity_block();

    // -----------------------------------------------------------------------
    // Sparsity
    //
    // The pattern is built as a DynamicSparsityPattern over the locally
    // relevant rows and then reduced with
    // SparsityTools::distribute_sparsity_pattern(), so that every rank ends up
    // knowing the entries of the rows it owns.
    // -----------------------------------------------------------------------
    void
    build_cell_sparsity(DynamicSparsityPattern &dsp);
    void
    build_cell_mass_sparsity(DynamicSparsityPattern &dsp);
    void
    build_trace_sparsity(DynamicSparsityPattern &dsp);
    void
    build_junction_sparsity(DynamicSparsityPattern &dsp);
    void
    build_rcr_sparsity(DynamicSparsityPattern &dsp);
    void
    build_trace_continuity_sparsity(DynamicSparsityPattern &dsp);
    void
    build_invariant_state_jacobian_matrix();
    void
    build_extended_sparsity_pattern();

    struct BoundaryFace
    {
      typename DoFHandler<dim, spacedim>::active_cell_iterator cell;
      unsigned int                                             face_no;
      types::global_dof_index a_hat_dof, u_hat_dof;
    };

    // Topology and trace indices only, rebuilt with face_dof_map after DoF
    // distribution. Geometry, labels and physical data are read during
    // assembly.
    std::vector<BoundaryFace> boundary_faces;


    std::vector<Point<spacedim>>                      initial_graph_points_;
    std::map<types::coarse_cell_id, InitialGraphCell> initial_graph_cells_;
    std::map<unsigned int, types::boundary_id>        initial_graph_boundaries_;
    InitialStateDiagnostics initial_state_diagnostics_;
    VectorType              initial_trace_weights_;

    void
    setup_network_physics(const NetworkPhysics &, const InitialGraph *);
    void
    set_initial_graph(const NetworkPhysics &, const InitialGraph &);

    void
    compute_steady_network_initial_solution(VectorType &, const double);
    void
    correct_initial_traces(VectorType &, const double);
    void
    assemble_cell_mass_matrix(MatrixType &, const bool inverse);
    const MatrixType &
    initial_cell_mass_inverse();

    void
    reconstruct_initial_derivative(const VectorType &,
                                   VectorType &,
                                   const double);
    void
    verify_initial_pair(const VectorType &,
                        const VectorType &,
                        const double,
                        const bool enforce_tolerance = true);



    void
    ensure_linear_system_matrix();

    friend void ::test();
  };

} // namespace MetricFlowX

// Native checkpoints currently support the explicitly instantiated 1D-in-3D
// flow system. Version zero archives retain their constant reservoir pressure.
namespace MetricFlowX::internal
{
  using RCRPhysicsCheckpoint = BloodFlowSystem<1, 3>::RCRPhysics;
}
BOOST_CLASS_VERSION(MetricFlowX::internal::RCRPhysicsCheckpoint, 1)

#endif // METRIC_FLOW_X_BLOOD_FLOW_SYSTEM_H
