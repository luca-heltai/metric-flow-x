/* --------------------------------------------------------------------------
 * Blood flow simulation in 1D (dim=1, spacedim=3), run on a
 * parallel::fullydistributed::Triangulation.
 *
 * Unknown layout:
 *   FESystem( FE_DGQ(fe_degree), 2,   -> comps 0,1 : cell  A, U
 *             FE_DGQ(1),        2 )   -> comps 2,3 : trace A_hat, U_hat
 *   Component 4 is FE_DGQ(0) on capacitive terminal cells and FE_Nothing
 *   elsewhere. The DoFHandler numbers the entire coupled system.
 *
 * Ownership follows the mesh partition: the rank owning a cell owns that
 * cell's cell-DoFs and its trace-DoFs, because every one of them is a DoF of
 * `dof_handler_`.  The only bookkeeping this file adds on top of deal.II is
 * face_dof_map, which records *which* of the four trace DoFs at a face is the
 * canonical one -- it does not decide who owns them.
 *
 * Assembly rule, obeyed by every routine below: read from the ghosted
 * vectors, write only rows this rank owns, and close with one compress().
 * --------------------------------------------------------------------------
 */
#include <deal.II/base/array_view.h>
#include <deal.II/base/function_parser.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/types.h>

#include <deal.II/distributed/tria_base.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_description.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparsity_tools.h>

#include <deal.II/meshworker/mesh_loop.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/vector_tools.h>

#include <boost/container/small_vector.hpp>

#include <idas/idas.h>
#include <metric_flow_x/blood_flow_system.h>
#include <metric_flow_x/ida_access.h>
#include <metric_flow_x/io/vtk_utils.h>

#ifdef METRIC_FLOW_X_WITH_PETSC
#  include <petscoptions.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <type_traits>

#include "io/table_input.h"

namespace MetricFlowX
{
  using namespace dealii;

  namespace
  {
    using internal::TableColumn;
    using internal::TableOutput;
    using ColumnType = TableColumn::Type;
    template <typename T>
    std::string
    csv_cell(const T &value)
    {
      if constexpr (std::is_convertible_v<T, std::string>)
        return value;
      else
        {
          std::ostringstream text;
          text.imbue(std::locale::classic());
          text << std::setprecision(std::numeric_limits<double>::max_digits10)
               << value;
          return text.str();
        }
    }

    // Serialize only the current record, preserving bounded memory and live
    // output even for long simulations. Rapidcsv owns quoting and escaping.
    void
    csv_write_record(std::ostream                   &stream,
                     const std::vector<std::string> &values)
    {
      rapidcsv::Document row("", rapidcsv::LabelParams(-1, -1));
      row.SetRow(0, values);
      row.Save(stream);
      stream.flush();
      AssertThrow(stream.good(), ExcMessage("Cannot write CSV record."));
    }

    template <typename... Values>
    void
    write_table_row(TableOutput &table, const Values &...values)
    {
      table.write({csv_cell(values)...});
    }

    std::string
    prepare_table_path(const std::string &directory,
                       const std::string &filename)
    {
      const auto path = std::filesystem::path(directory) / filename;
      if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
      return path.string();
    }

    // The action must not contain collectives: all ranks report I/O failures
    // before any caller can enter its next collective.
    template <typename Action>
    void
    collective_table_action(const MPI_Comm communicator, const Action &action)
    {
      std::string error;
      try
        {
          action();
        }
      catch (const std::exception &exception)
        {
          error = exception.what();
        }
      for (const auto &message :
           Utilities::MPI::all_gather(communicator, error))
        AssertThrow(message.empty(), ExcMessage(message));
    }

  } // namespace

  // ===========================================================================
  // IDA statistics access shim.
  //
  // SUNDIALS::IDA keeps its `ida_mem` handle private, but IDAGetNumSteps and
  // friends need it.  An explicit instantiation may name a private member, so
  // Planter<&IDA::ida_mem> captures the pointer-to-member and exposes it
  // through the ADL-found friend steal().  Same trick as the pre-MetricFlowX
  // driver; it lives in exactly one translation unit.
  // ===========================================================================
  namespace internal_ida_access
  {
    struct IdaMemAccessor
    {
      using type = void *dealii::SUNDIALS::IDA<VectorType>::*;
      friend type        steal(IdaMemAccessor);
    };

    template <IdaMemAccessor::type M>
    struct Planter
    {
      friend IdaMemAccessor::type
      steal(IdaMemAccessor)
      {
        return M;
      }
    };

    template struct Planter<&dealii::SUNDIALS::IDA<VectorType>::ida_mem>;

#if DEAL_II_SUNDIALS_VERSION_GTE(7, 0, 0)
    struct IdaContextAccessor
    {
      using type = SUNContext dealii::SUNDIALS::IDA<VectorType>::*;
      friend type             steal(IdaContextAccessor);
    };

    template <IdaContextAccessor::type M>
    struct ContextPlanter
    {
      friend IdaContextAccessor::type
      steal(IdaContextAccessor)
      {
        return M;
      }
    };

    template struct ContextPlanter<&dealii::SUNDIALS::IDA<VectorType>::ida_ctx>;
#endif

    inline void *
    get_ida_mem(const dealii::SUNDIALS::IDA<VectorType> &ida)
    {
      return ida.*steal(IdaMemAccessor{});
    }
  } // namespace internal_ida_access

  namespace internal
  {
    // Shared with the runner's supported SUNDIALS tolerance-weight adapter.
    void *
    native_ida_memory(const SUNDIALS::IDA<VectorType> &ida)
    {
      return internal_ida_access::get_ida_mem(ida);
    }

#if DEAL_II_SUNDIALS_VERSION_GTE(7, 0, 0)
    SUNContext
    native_ida_context(const SUNDIALS::IDA<VectorType> &ida)
    {
      return ida.*steal(internal_ida_access::IdaContextAccessor{});
    }
#endif
  } // namespace internal

  // ==========================================================================
  // Constructor
  // ==========================================================================
  template <int dim, int spacedim>
  BloodFlowSystem<dim, spacedim>::BloodFlowSystem(const MPI_Comm comm)
    : ParameterAcceptor("MetricFlowSystem<" + std::to_string(dim) + ", " +
                        std::to_string(spacedim) + ">")
    , mpi_communicator_(comm)
    , n_mpi_processes(Utilities::MPI::n_mpi_processes(comm))
    , this_mpi_process(Utilities::MPI::this_mpi_process(comm))
    , pcout(std::cout, this_mpi_process == 0)
    , computing_timer(mpi_communicator_,
                      pcout,
                      TimerOutput::summary,
                      TimerOutput::wall_times)
    , direct_solver_control(1000, 1e-10)
    , par("Metric Flow Parameters",
          {"rho", "mu", "xi", "m", "Rt"},
          {1060, 0.004, 2.0, 0.5, 0.5},
          {"Density",
           "Viscosity coefficient",
           "Profile constant for friction term",
           "Tube law exponent",
           "Reflection coefficient at outflow boundary"})
    , triangulation_(mpi_communicator_)
    , dof_handler_(triangulation_)
    , rhs_function("Functions",
                   "0.0; 0.0",
                   "RHS expression",
                   par,
                   dealii::FunctionParser<spacedim>::default_variable_names() +
                     ",t")
    , exact_solution(
        "Functions",
        "1e-4; 0.0; 0.0; 0.0",
        "Exact solution",
        par,
        dealii::FunctionParser<spacedim>::default_variable_names() + ",t")
    , inflow_function("Functions", "0.0", "Inflow function", par, "x,t")
  {
    add_parameter("Finite element degree", fe_degree);
    add_parameter(
      "Minimum positive area",
      minimum_positive_area_,
      "Numerical area floor in m^2. Set before setup; finite and strictly positive.",
      this->prm,
      Patterns::Double(0.));
    add_parameter("Problem constants", constants);
    add_parameter("Output filename", output_filename);
    add_parameter(
      "Write solution output",
      write_solution_output,
      "Write solution VTU and vessel CSV files and evaluate output diagnostics.");
    add_parameter("Use direct solver", use_direct_solver);
    add_parameter("Condense cell unknowns",
                  condense_cell_unknowns,
                  "Direct solver only: eliminate the cell unknowns cell by "
                  "cell and factorize the trace system with MUMPS. Exact; "
                  "requires the PETSc backend with MUMPS.");
    add_parameter(
      "Reduce to junction heads",
      reduce_to_junction_heads,
      "With Condense cell unknowns: solve the trace system through one "
      "head unknown per junction (vessels of one cell between junctions "
      "and uncoupled terminals); otherwise the trace system is used.");
    add_parameter("Initial state source", initial_state_source);
    add_parameter("Initial condition policy", initial_condition_policy);
    add_parameter("Initial consistency tolerance",
                  initial_consistency_tolerance);
    add_parameter("Initial consistency maximum iterations",
                  initial_consistency_max_iterations);
    add_parameter("Check Jacobian at startup", check_initial_jacobian);

    add_parameter("Use componentwise absolute tolerances",
                  use_componentwise_tolerances);
    add_parameter("Area absolute tolerance fraction",
                  area_absolute_tolerance_fraction);
    add_parameter("Velocity absolute tolerance", velocity_absolute_tolerance);
    add_parameter("Capacitor pressure absolute tolerance",
                  capacitor_absolute_tolerance);
    add_parameter(
      "Print current statistics",
      print_statistics,
      "Print IDA progress at every output callback, independently of file cadence.");
    add_parameter("Write flow regime diagnostics",
                  write_flow_regime_diagnostics);
    add_parameter("Mach warning threshold", mach_warning_threshold);

    add_parameter("Number of refinement cycles", n_refinement_cycles);
    add_parameter("Number of global refinement", n_global_refinements);
    add_parameter("Theta (penalty parameter)", theta);
    add_parameter("Theta Boundary (stability parameter)", theta_bd);
    add_parameter("Gamma (Total pressure factor)", gamma);
    add_parameter("Verbosity (console depth)", verbosity);
    add_parameter("Output directory", output_directory);
    add_parameter(
      "Output vessel CSV file",
      output_vessel_csv_file,
      "One midpoint probe table (.csv or .h5) relative to Output directory, or absolute. Empty disables vessel probes.");
    add_parameter(
      "Vessel probe IDs",
      vessel_probe_ids,
      "Comma-separated vessel IDs for midpoint probes. Empty selects all vessels.");
    add_parameter(
      "Output time interval",
      time_interval,
      "Positive value sets the interval between written outputs; zero writes "
      "at every IDA callback.");
    add_parameter("Numerical flux type", numerical_flux_type_str);
    add_parameter(
      "Interior transmission",
      interior_transmission_str,
      "Match state values (legacy) or physical area and momentum fluxes.",
      this->prm,
      Patterns::Selection("state|flux"));
    add_parameter("Use Riemann Invariants", use_riemann_invariants);
    add_parameter("Use junction mesh", use_junction_mesh);
    add_parameter("Mesh partitioning",
                  mesh_partitioning,
                  "Weighted vessel graph (requires METIS), or legacy zorder.",
                  this->prm,
                  Patterns::Selection("graph|zorder"));
    add_parameter("Partition junction weight",
                  partition_junction_weight,
                  "Positive graph edge weight at shared mesh vertices.",
                  this->prm,
                  Patterns::Integer(1));
    add_parameter("Partition terminal connection weight",
                  partition_terminal_weight,
                  "Positive graph edge weight for peripheral resistive links.",
                  this->prm,
                  Patterns::Integer(1));
    add_parameter("Partition imbalance tolerance",
                  partition_imbalance,
                  "Allowed maximum load excess relative to the mean.",
                  this->prm,
                  Patterns::Double(0., 1.));
    add_parameter("Partition contiguous parts",
                  partition_contiguous,
                  "Ask METIS for connected parts (graph partitioning only). "
                  "Contiguity can cost much balance on large trees.");
    add_parameter("PETSc options",
                  petsc_options,
                  "Options added to the PETSc options database, e.g. "
                  "'-mat_mumps_icntl_20 0'. PETSc backend only.");
    add_parameter("Outlet boundary condition type", outlet_type);
    add_parameter("Vtk file path for mesh input", vtk_file_path);
    add_parameter("Wall model",
                  wall_model,
                  "Elastic square-root pressure-area relation.");
    add_parameter("Viscoelastic wall",
                  viscoelastic_wall,
                  "Must be false for the square-root wall.");
    add_parameter(
      "Terminal parameter source",
      terminal_parameter_source,
      "VTK preserves legacy mesh values; Parameters uses defaults and optional CSV or HDF5 overrides.",
      this->prm,
      Patterns::Selection("VTK|Parameters"));
    add_parameter("Terminal parameters CSV file", terminal_parameters_csv_file);
    add_parameter(
      "Terminal connections CSV file",
      terminal_connections_csv_file,
      "Optional undirected resistor graph: boundary0,boundary1,resistance. "
      "Connects capacitor pressures (C>0) or trace pressures (C=0); "
      "replaces the connected terminals' fixed downstream closure.");
    add_parameter("Default terminal R1", default_terminal_r1);
    add_parameter("Default terminal R2", default_terminal_r2);
    add_parameter("Default terminal C", default_terminal_c);
    add_parameter("Default terminal P_out", default_terminal_p_out);

    add_parameter("Inflow CSV file", inflow_csv_file);
    add_parameter("Inflow CSV period", inflow_csv_period);
    add_parameter(
      "Output terminal CSV file",
      output_terminal_csv_file,
      "Table path (.csv or .h5) relative to Output directory, or absolute; empty disables terminal output.");

    add_parameter(
      "Output network terminals CSV file",
      output_network_terminals_csv_file,
      "Table path (.csv or .h5) relative to Output directory, or absolute; empty disables output.");
    add_parameter("Wall exchange momentum",
                  wall_exchange_momentum,
                  "Axial momentum carried by fluid crossing the wall.",
                  ParameterAcceptor::prm,
                  Patterns::Selection("zero_axial_momentum|mean_velocity"));
    add_parameter(
      "Output mass conservation CSV file",
      output_mass_conservation_csv_file,
      "Table path (.csv or .h5) relative to Output directory, or absolute; empty disables output.");
    add_parameter(
      "Output IDA statistics CSV file",
      output_ida_statistics_csv_file,
      "Table path (.csv or .h5) relative to Output directory, or absolute; empty disables output.");
    add_parameter(
      "Output IDA step history CSV file",
      output_ida_step_history_csv_file,
      "Table path (.csv or .h5) relative to Output directory, or absolute; empty disables output.");
    add_parameter(
      "Output IDA internal steps CSV file",
      output_ida_internal_steps_csv_file,
      "Table path (.csv or .h5) relative to Output directory, or absolute; empty disables output.");
    add_parameter(
      "Output scaling timings CSV file",
      output_scaling_timings_csv_file,
      "Table path (.csv or .h5) relative to Output directory, or absolute; empty disables output.");
    add_parameter(
      "Output flow regime CSV file",
      output_flow_regime_csv_file,
      "Table path (.csv or .h5) relative to Output directory, or absolute; empty disables output.");

    add_parameter(
      "Jacobian export file (Matrix Market)",
      jacobian_export_filename,
      "If non-empty, the first assembled IDA Jacobian is written to this file "
      "in Matrix Market format. Leave empty to disable.");
    add_parameter("Jacobian export time",
                  jacobian_export_time,
                  "Export the first Jacobian assembled at or after this time.");
    this->enter_subsection("IDA parameters");
    this->enter_my_subsection(this->prm);
    ida_parameters.add_parameters(this->prm);
    this->leave_my_subsection(this->prm);
    this->leave_subsection();
  }

  // ============================================================================
  // initialize_params
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::initialize_params(const std::string &filename)
  {
    initialize_params(filename, "last_used_parameters.prm");
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::apply_petsc_options() const
  {
    if (petsc_options.find_first_not_of(" \t") == std::string::npos)
      return;
#ifdef METRIC_FLOW_X_WITH_PETSC
    // Entries read later override earlier ones, including PETSC_OPTIONS.
    const PetscErrorCode error =
      PetscOptionsInsertString(nullptr, petsc_options.c_str());
    AssertThrow(error == 0,
                ExcMessage("PETSc rejected 'PETSc options': " + petsc_options));
#else
    AssertThrow(false,
                ExcMessage("'PETSc options' requires the PETSc backend."));
#endif
  }



  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::initialize_params(
    const std::string &filename,
    const std::string &output_filename)
  {
    TimerOutput::Scope t(computing_timer, "initialize_params");
    derivative_jacobian_is_current_ = false;

    ParameterAcceptor::initialize(filename,
                                  "",
                                  ParameterHandler::Short,
                                  this->prm,
                                  ParameterHandler::Short);
    apply_petsc_options();

    std::string parameter_output_error;
    if (this_mpi_process == 0 && !output_filename.empty())
      try
        {
          const auto parent =
            std::filesystem::path(output_filename).parent_path();
          if (!parent.empty())
            std::filesystem::create_directories(parent);
          this->prm.print_parameters(output_filename, ParameterHandler::Short);
        }
      catch (const std::exception &error)
        {
          parameter_output_error = error.what();
        }
    parameter_output_error =
      Utilities::MPI::broadcast(mpi_communicator_, parameter_output_error, 0);
    AssertThrow(parameter_output_error.empty(),
                ExcMessage("Could not write parameter snapshot: " +
                           parameter_output_error));

    finalize_parameter_initialization();
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::finalize_parameter_initialization()
  {
    AssertThrow(wall_model == "Square root" && !viscoelastic_wall,
                ExcMessage("Select the elastic Square root wall model."));
    AssertThrow(std::isfinite(time_interval) && time_interval >= 0.0,
                ExcMessage("Output time interval must be finite and "
                           "non-negative."));
    if (time_interval > 0.0)
      AssertThrow(ida_parameters.initial_time + time_interval >
                      ida_parameters.initial_time &&
                    ida_parameters.final_time - time_interval <
                      ida_parameters.final_time,
                  ExcMessage("Output time interval is too small to be "
                             "represented at the simulation time scale."));

    // deallog is written by rank 0 only; every other rank stays silent so that
    // the console is readable and the log file is not written K times over.
    deallog.depth_console(this_mpi_process == 0 ? verbosity : 0);
    deallog.depth_file(this_mpi_process == 0 ? verbosity : 0);

    for (const double value : {area_absolute_tolerance_fraction,
                               velocity_absolute_tolerance,
                               capacitor_absolute_tolerance,
                               mach_warning_threshold})
      AssertThrow(
        std::isfinite(value) && value > 0.0,
        ExcMessage(
          "Component tolerance scales and Mach threshold must be finite and positive."));

    AssertThrow(
      terminal_parameter_source == "Parameters" ||
        terminal_parameters_csv_file.empty(),
      ExcMessage(
        "Terminal parameters CSV file requires Terminal parameter source = Parameters."));


    AssertThrow(initial_state_source == "rest" ||
                  initial_state_source == "steady network",
                ExcMessage(
                  "Initial state source must be rest or steady network."));
    AssertThrow(initial_condition_policy == "native" ||
                  initial_condition_policy == "IDA",
                ExcMessage("Initial condition policy must be native or IDA."));
    AssertThrow(
      std::isfinite(initial_consistency_tolerance) &&
        initial_consistency_tolerance > 0. &&
        initial_consistency_tolerance < 1. &&
        initial_consistency_max_iterations > 0,
      ExcMessage(
        "Initial consistency needs a tolerance in (0,1) and a positive iteration limit."));

    exact_solution.update_constants(par);
    rhs_function.update_constants(par);
    inflow_function.update_constants(par);
    AssertThrow(std::isfinite(inflow_csv_period) && inflow_csv_period >= 0.0,
                ExcMessage(
                  "Inflow CSV period must be finite and nonnegative."));
    AssertThrow(!inflow_csv_file.empty() || inflow_csv_period == 0.0,
                ExcMessage("Inflow CSV period requires an Inflow CSV file."));
    inflow_series = InflowSeries{};
    if (!loading_checkpoint_ && !inflow_csv_file.empty())
      {
        inflow_series.read(inflow_csv_file, inflow_csv_period);
        inflow_series.value(ida_parameters.initial_time);
        inflow_series.value(ida_parameters.final_time);
      }

    if (interior_transmission_str == "state")
      interior_transmission = InteriorTransmission::state;
    else if (interior_transmission_str == "flux")
      interior_transmission = InteriorTransmission::flux;
    else
      AssertThrow(false,
                  ExcMessage("Unknown interior transmission: " +
                             interior_transmission_str));

    if (numerical_flux_type_str == "HLL")
      numerical_flux_type = NumericalFluxType::HLL;
    else if (numerical_flux_type_str == "HLL_HDG")
      numerical_flux_type = NumericalFluxType::HLL_HDG;
    else if (numerical_flux_type_str == "LAX_FRIEDRICHS")
      numerical_flux_type = NumericalFluxType::LAX_FRIEDRICHS;
    else
      AssertThrow(false,
                  ExcMessage("Unknown numerical flux type: " +
                             numerical_flux_type_str));
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::prescribed_inflow(const double t)
  {
    inflow_function.set_time(t);
    return inflow_series.empty() ? inflow_function.value(Point<1>(0.)) :
                                   inflow_series.value(t);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::validate_minimum_positive_area() const
  {
    const bool valid =
      std::isfinite(minimum_positive_area_) && minimum_positive_area_ > 0.;
    AssertThrow(
      Utilities::MPI::min(valid ? 1u : 0u, mpi_communicator_) == 1,
      ExcMessage(
        "Minimum positive area must be finite and strictly positive (m^2)."));
    const double reference =
      Utilities::MPI::broadcast(mpi_communicator_, minimum_positive_area_, 0);
    AssertThrow(
      Utilities::MPI::min(minimum_positive_area_ == reference ? 1u : 0u,
                          mpi_communicator_) == 1,
      ExcMessage("Minimum positive area must be identical on every rank."));
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::setup()
  {
    setup(MeshInitializer{});
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::setup(const MeshInitializer &initialize_mesh)
  {
    create_triangulation(initialize_mesh);
    setup_system();
    initialize_terminal_capacitors();
    build_per_cell_mass_inv();
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::setup(const NetworkPhysics &physics)
  {
    setup_network_physics(physics, nullptr);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::setup(const NetworkPhysics &physics,
                                        const InitialGraph   &initial_graph)
  {
    setup_network_physics(physics, &initial_graph);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::setup_network_physics(
    const NetworkPhysics &physics,
    const InitialGraph   *initial_graph)
  {
    validate_minimum_positive_area();
    bool valid =
      triangulation_.n_global_active_cells() > 0 &&
      dof_handler_.n_dofs() == 0 && !physics.vessels.empty() &&
      physics.vessels.size() < std::numeric_limits<int>::max() &&
      (initial_state_source == "rest" ||
       (initial_graph != nullptr && requests_steady_network_initialization()));
    unsigned int expected = 0;
    for (const auto &[id, v] : physics.vessels)
      {
        valid =
          valid && id == expected++ && id < numbers::invalid_material_id &&
          v.a0 > 0. && v.a_d > 0. && v.r_d > 0. && v.L > 0. &&
          v.dynamic_viscosity >= 0. &&
          ((v.r_in == 0. && v.r_out == 0.) || (v.r_in > 0. && v.r_out > 0.));
        for (const double value : {v.a0,
                                   v.r_d,
                                   v.a_d,
                                   v.E,
                                   v.h_wall,
                                   v.p_d,
                                   v.p0,
                                   v.L,
                                   v.r_in,
                                   v.r_out,
                                   v.dynamic_viscosity})
          valid = valid && std::isfinite(value);
        valid = valid && v.E > 0. && v.h_wall > 0.;
      }
    for (const auto &[id, terminal] : physics.terminals)
      {
        valid = valid && id != 0 && id != 255 &&
                id != numbers::invalid_boundary_id && terminal.R1 >= 0. &&
                terminal.R2 > 0. && terminal.C >= 0.;
        for (const double value :
             {terminal.R1, terminal.R2, terminal.C, terminal.P_out})
          {
            valid = valid && std::isfinite(value);
          }
      }
    valid = valid && (physics.sealed_terminals.empty() || outlet_type == "RCR");
    for (const auto id : physics.sealed_terminals)
      valid = valid && id != 0 && id != 255 &&
              id != numbers::invalid_boundary_id &&
              !physics.terminals.count(id);
    std::set<std::pair<types::boundary_id, types::boundary_id>> connections;
    for (const auto &connection : physics.terminal_connections)
      {
        const auto a = connection.boundary0, b = connection.boundary1;
        valid = valid && a != b && physics.terminals.count(a) &&
                physics.terminals.count(b) &&
                std::isfinite(connection.resistance) &&
                connection.resistance > 0. &&
                connections.emplace(std::min(a, b), std::max(a, b)).second;
      }
    AssertThrow(
      Utilities::MPI::min(valid ? 1u : 0u, mpi_communicator_) == 1,
      ExcMessage(
        "In-memory setup requires a prepared mesh, undistributed DoFs, "
        "compact vessel ids, valid physics and either the native rest seed "
        "or an explicit initialization graph for steady network."));
    auto       coefficients = Utilities::pack(physics);
    const auto controls =
      Utilities::pack(std::vector<std::string>{wall_model, outlet_type});
    coefficients.insert(coefficients.end(), controls.begin(), controls.end());
    // Only coefficient tables are compared. No mesh geometry or incidence is
    // collected, including when a rank owns no cells.
    const auto reference =
      Utilities::MPI::broadcast(mpi_communicator_, coefficients, 0);
    AssertThrow(Utilities::MPI::min(coefficients == reference ? 1u : 0u,
                                    mpi_communicator_) == 1,
                ExcMessage(
                  "In-memory physics must be identical on every rank."));

    std::map<unsigned int, unsigned int> degree;
    for (const auto &cell : triangulation_.active_cell_iterators())
      if (!cell->is_artificial())
        for (const auto vertex : cell->vertex_indices())
          ++degree[cell->vertex_index(vertex)];
    std::map<types::boundary_id, std::pair<unsigned int, unsigned int>> ports;
    for (const auto &cell : triangulation_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          valid = valid && physics.vessels.count(cell->material_id()) &&
                  cell->vertex(0).distance(cell->vertex(1)) > 0.;
          for (const auto vertex : cell->vertex_indices())
            for (unsigned int d = 0; d < spacedim; ++d)
              valid = valid && std::isfinite(cell->vertex(vertex)[d]);
          for (const auto face : cell->face_indices())
            if (cell->face(face)->at_boundary() &&
                degree[cell->face(face)->vertex_index(0)] == 1)
              {
                const auto bid = cell->face(face)->boundary_id();
                valid          = valid && bid != 255;
                if (bid != 0)
                  {
                    valid      = valid && (physics.terminals.count(bid) ||
                                      physics.sealed_terminals.count(bid));
                    auto &port = ports[bid];
                    port.first = cell->material_id();
                    ++port.second;
                  }
              }
        }
    AssertThrow(Utilities::MPI::min(valid ? 1u : 0u, mpi_communicator_) == 1,
                ExcMessage(
                  "Prepared mesh has invalid geometry or missing physics."));
    std::map<types::boundary_id, std::pair<unsigned int, unsigned int>>
      global_ports;
    for (const auto &entries :
         Utilities::MPI::all_gather(mpi_communicator_, ports))
      for (const auto &[bid, port] : entries)
        {
          auto &global = global_ports[bid];
          global.first = port.first;
          global.second += port.second;
        }
    AssertThrow(
      global_ports.size() ==
          physics.terminals.size() + physics.sealed_terminals.size() &&
        std::all_of(global_ports.begin(),
                    global_ports.end(),
                    [](const auto &entry) { return entry.second.second == 1; }),
      ExcMessage("Each terminal must identify exactly one mesh endpoint."));

    if (initial_graph != nullptr)
      set_initial_graph(physics, *initial_graph);
    else
      {
        initial_graph_points_.clear();
        initial_graph_cells_.clear();
        initial_graph_boundaries_.clear();
      }

    vessel_map.clear();
    for (const auto &[id, v] : physics.vessels)
      {
        VesselPhysicalProperties value;
        static_cast<VesselProperties &>(value) = v;
        value.beta_p                           = compute_beta_p(v.E, v.h_wall);
        vessel_map.emplace(id, value);
      }
    rcr_map             = physics.terminals;
    sealed_terminal_ids = physics.sealed_terminals;
    vessel_terminals.clear();
    for (const auto &[bid, port] : global_ports)
      if (rcr_map.count(bid))
        vessel_terminals[port.first].insert(bid);
    input_terminal_connections = physics.terminal_connections;
    in_memory_physics          = true;
    setup_system();
    initialize_terminal_capacitors();
    build_per_cell_mass_inv();
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::set_initial_graph(
    const NetworkPhysics &physics,
    const InitialGraph   &graph)
  {
    bool valid = !graph.cells.empty() && !graph.points.empty() &&
                 graph.points.size() < std::numeric_limits<unsigned int>::max();
    std::vector<unsigned int> degree(graph.points.size(), 0);
    for (const auto &point : graph.points)
      for (unsigned int d = 0; d < spacedim; ++d)
        valid = valid && std::isfinite(point[d]);
    for (const auto &[id, edge] : graph.cells)
      {
        const bool indices = edge.node0 < graph.points.size() &&
                             edge.node1 < graph.points.size() &&
                             edge.node0 != edge.node1;
        valid = valid && id != numbers::invalid_coarse_cell_id && indices &&
                physics.vessels.count(edge.vessel_id);
        if (indices)
          {
            ++degree[edge.node0];
            ++degree[edge.node1];
            valid = valid && graph.points[edge.node0].distance(
                               graph.points[edge.node1]) > 0.;
          }
      }
    std::set<types::boundary_id> terminal_ids;
    for (const auto &[node, bid] : graph.boundaries)
      {
        valid = valid && node < degree.size() && bid != 255 &&
                (bid == 0 || physics.terminals.count(bid) ||
                 physics.sealed_terminals.count(bid));
        if (node < degree.size())
          valid = valid && degree[node] == 1;
        if (bid != 0)
          valid = valid && terminal_ids.insert(bid).second;
      }
    for (unsigned int node = 0; node < degree.size(); ++node)
      valid = valid && degree[node] > 0 &&
              (degree[node] != 1 || graph.boundaries.count(node));
    // Continuous Q1 vertex DoFs provide global native identities on this same
    // mesh, including distributed junctions. No coordinates are deduplicated
    // and no flow DoFs or execution grid are modified; no algebraic vector or
    // matrix is built. Only temporary vertex-identity metadata is retained.
    // Unlike GridTools' active-vertex map, native DoF communication does not
    // interpret a peer index as a local vertex number on 1D junctions.
    DoFHandler<dim, spacedim> vertex_dofs(triangulation_);
    vertex_dofs.distribute_dofs(FE_Q<dim, spacedim>(1));
    std::map<unsigned int, types::global_vertex_index> native_vertices;
    for (const auto &cell : vertex_dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        for (const auto vertex : cell->vertex_indices())
          native_vertices.emplace(cell->vertex_index(vertex),
                                  cell->vertex_dof_index(vertex, 0));
    std::vector<std::pair<types::global_vertex_index, unsigned int>> vertex_ids;
    std::set<types::coarse_cell_id>                                  owned_ids;
    for (const auto &cell : triangulation_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto id = cell->id().get_coarse_cell_id();
          owned_ids.insert(id);
          const auto found = graph.cells.find(id);
          valid            = valid && found != graph.cells.end();
          if (found != graph.cells.end())
            {
              const auto &edge = found->second;
              valid            = valid && edge.vessel_id == cell->material_id();
              if (edge.node0 < graph.points.size() &&
                  edge.node1 < graph.points.size())
                {
                  typename Triangulation<dim, spacedim>::cell_iterator coarse(
                    cell);
                  while (coarse->level() > 0)
                    coarse = coarse->parent();
                  valid = valid &&
                          coarse->vertex(0) == graph.points[edge.node0] &&
                          coarse->vertex(1) == graph.points[edge.node1];
                  for (const auto coarse_face : coarse->face_indices())
                    for (const auto face : cell->face_indices())
                      if (cell->vertex_index(face) ==
                          coarse->vertex_index(coarse_face))
                        vertex_ids.emplace_back(
                          native_vertices.at(cell->vertex_index(face)),
                          coarse_face == 0 ? edge.node0 : edge.node1);
                  for (const auto face : cell->face_indices())
                    if (cell->face(face)->at_boundary() &&
                        cell->face(face)->boundary_id() != 255)
                      {
                        const auto node = face == 0 ? edge.node0 : edge.node1;
                        const auto boundary = graph.boundaries.find(node);
                        valid = valid && boundary != graph.boundaries.end();
                        if (boundary != graph.boundaries.end())
                          valid = valid && boundary->second ==
                                             cell->face(face)->boundary_id();
                      }
                }
            }
        }
    std::set<types::coarse_cell_id> all_ids;
    for (const auto &ids :
         Utilities::MPI::all_gather(mpi_communicator_, owned_ids))
      all_ids.insert(ids.begin(), ids.end());
    std::map<types::global_vertex_index, unsigned int> native_to_graph;
    std::map<unsigned int, types::global_vertex_index> graph_to_native;
    for (const auto &ids :
         Utilities::MPI::all_gather(mpi_communicator_, vertex_ids))
      for (const auto &[native, node] : ids)
        {
          const auto [n, n_added] = native_to_graph.emplace(native, node);
          const auto [g, g_added] = graph_to_native.emplace(node, native);
          valid                   = valid && (n_added || n->second == node) &&
                  (g_added || g->second == native);
        }
    valid = valid && graph_to_native.size() == graph.points.size();
    valid = valid && all_ids.size() == graph.cells.size() &&
            terminal_ids.size() ==
              physics.terminals.size() + physics.sealed_terminals.size();
    AssertThrow(
      Utilities::MPI::min(valid ? 1u : 0u, mpi_communicator_) == 1,
      ExcMessage(
        "Initialization graph does not match the prepared mesh cell/material/endpoint identities."));
    const auto packed = Utilities::pack(graph);
    const auto reference =
      Utilities::MPI::broadcast(mpi_communicator_, packed, 0);
    AssertThrow(Utilities::MPI::min(packed == reference ? 1u : 0u,
                                    mpi_communicator_) == 1,
                ExcMessage(
                  "Initialization graph must be identical on every rank."));
    initial_graph_points_     = graph.points;
    initial_graph_cells_      = graph.cells;
    initial_graph_boundaries_ = graph.boundaries;
  }

  template <int dim, int spacedim>
  VectorType
  BloodFlowSystem<dim, spacedim>::make_state() const
  {
    return VectorType(locally_owned_dofs_, mpi_communicator_);
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::reference_area(
    const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
    const Point<spacedim>                                          &x) const
  {
    AssertThrow(dof_handler_.n_dofs() > 0 &&
                  &cell->get_dof_handler() == &dof_handler_ &&
                  !cell->is_artificial(),
                ExcMessage("Reference area needs a set-up system and a "
                           "locally owned or ghost cell of its DoFHandler."));
    return compute_a_d_at_point(cell, x);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::interpolate_reference_area(
    VectorType &area) const
  {
    AssertThrow(dof_handler_.n_dofs() > 0 &&
                  area.size() == dof_handler_.n_dofs() &&
                  area.locally_owned_elements() == locally_owned_dofs_,
                ExcMessage("Reference area needs a set-up system and a vector "
                           "with the layout of make_state()."));
    area = 0.;
    std::vector<types::global_dof_index> dofs;
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          dofs.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(dofs);
          for (unsigned int i = 0; i < dofs.size(); ++i)
            if (cell->get_fe().system_to_component_index(i).first == 0)
              area(dofs[i]) =
                compute_a_d_at_point(cell, support_point(cell, i));
          for (const auto f : cell->face_indices())
            area(face_trace_dofs(dofs, f).first) = compute_a_d_at_face(cell, f);
        }
    area.compress(VectorOperation::insert);
  }

  template <int dim, int spacedim>
  VectorType
  BloodFlowSystem<dim, spacedim>::make_absolute_tolerances() const
  {
    auto result = make_state();
    result      = velocity_absolute_tolerance;
    std::vector<types::global_dof_index> indices(
      fe_collection_.max_dofs_per_cell());
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          indices.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(indices);
          const double reference_area = std::min(compute_a_d_at_face(cell, 0),
                                                 compute_a_d_at_face(cell, 1));
          for (unsigned int i = 0; i < indices.size(); ++i)
            {
              const auto component =
                cell->get_fe().system_to_component_index(i).first;
              if (component == 0 || component == 2)
                result(indices[i]) =
                  area_absolute_tolerance_fraction * reference_area;
            }
        }
    for (const auto index : rcr_dofs_owned)
      result(index) = capacitor_absolute_tolerance;
    result.compress(VectorOperation::insert);
    return result;
  }

  template <int dim, int spacedim>
  std::map<unsigned int, double>
  BloodFlowSystem<dim, spacedim>::maximum_mach_numbers(const VectorType &state)
  {
    update_ghosted_vectors(state);
    std::map<unsigned int, unsigned int> offsets;
    for (const auto &[id, vessel] : vessel_map)
      {
        (void)vessel;
        const unsigned int next = offsets.size();
        offsets.emplace(id, next);
      }
    std::vector<double> local(offsets.size(), 0.0), global(offsets.size());
    const QGauss<dim>   quadrature(fe_degree + 2);
    hp::FEValues<dim, spacedim>      hp_values(fe_collection_,
                                          hp::QCollection<dim>(quadrature),
                                          update_values);
    const FEValuesExtractors::Scalar area(0), velocity(1);
    std::vector<double> areas(quadrature.size()), velocities(quadrature.size());
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const unsigned int id   = cell->material_id();
          double            &peak = local[offsets.at(id)];
          hp_values.reinit(cell);
          const auto &values = hp_values.get_present_fe_values();
          values[area].get_function_values(y_relevant, areas);
          values[velocity].get_function_values(y_relevant, velocities);
          for (unsigned int q = 0; q < quadrature.size(); ++q)
            peak = std::max(peak,
                            std::abs(velocities[q]) /
                              compute_wave_speed(areas[q], cell));
          for (const auto face : cell->face_indices())
            {
              double a, u;
              get_face_trace(y_relevant, cell, face, a, u);
              peak = std::max(
                peak,
                std::abs(u) /
                  compute_wave_speed(a, id, compute_a_d_at_face(cell, face)));
            }
        }
    Utilities::MPI::max(ArrayView<const double>(local),
                        mpi_communicator_,
                        ArrayView<double>(global));
    std::map<unsigned int, double> result;
    for (const auto &[id, offset] : offsets)
      result.emplace(id, global[offset]);
    return result;
  }

  template <int dim, int spacedim>
  bool
  BloodFlowSystem<dim, spacedim>::has_admissible_wall_states(
    const VectorType &state) const
  {
    TimerOutput::Scope timer(computing_timer, "check_wall_domain");
    update_ghosted_vectors(state);
    unsigned int invalid = 0;
    for (const auto i : locally_owned_dofs_)
      if (!std::isfinite(state(i)))
        invalid = 1;
    const auto admissible = [this, &invalid](double       a,
                                             unsigned int vid,
                                             double       reference) {
      if (!std::isfinite(a) || a <= 0.)
        return false;
      a                    = std::max(a, minimum_positive_area_);
      const double modulus = a * compute_pressure_derivative(a, vid, reference);
      const bool   valid   = std::isfinite(modulus) && modulus > 0.;
      if (!valid && invalid == 0 && verbosity > 1)
        deallog << "Recoverable wall-domain rejection: vessel " << vid
                << ", A/Aref=" << a / reference << ", A*dP/dA=" << modulus
                << std::endl;
      return valid;
    };
    const QGauss<dim>                quadrature(std::max(fe_degree, 1u) + 1);
    hp::FEValues<dim, spacedim>      hp_values(fe_collection_,
                                          hp::QCollection<dim>(quadrature),
                                          update_values |
                                            update_quadrature_points);
    const FEValuesExtractors::Scalar area(0);
    std::vector<double>              areas(quadrature.size()),
      local(fe_collection_.max_dofs_per_cell());
    std::vector<types::global_dof_index> indices(
      fe_collection_.max_dofs_per_cell());
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto vid = cell->material_id();
          hp_values.reinit(cell);
          const auto &values = hp_values.get_present_fe_values();
          indices.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(indices);
          local.resize(indices.size());
          state.extract_subvector_to(indices, local);
          values[area].get_function_values_from_local_dof_values(local, areas);
          for (unsigned int q = 0; q < quadrature.size(); ++q)
            if (!admissible(areas[q],
                            vid,
                            compute_a_d_at_point(cell,
                                                 values.quadrature_point(q))))
              invalid = 1;
          for (const auto f : cell->face_indices())
            {
              Point<dim> xi;
              xi[0]            = f;
              double cell_area = 0.;
              for (unsigned int i = 0; i < local.size(); ++i)
                if (cell->get_fe().system_to_component_index(i).first == 0)
                  cell_area += local[i] * cell->get_fe().shape_value(i, xi);
              const auto   trace     = face_trace_dofs(indices, f);
              const double reference = compute_a_d_at_face(cell, f);
              if (!admissible(cell_area, vid, reference) ||
                  !admissible(state(trace.first), vid, reference))
                invalid = 1;
            }
        }
    return Utilities::MPI::max(invalid, mpi_communicator_) == 0;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::report_flow_regime(const VectorType &state,
                                                     const double      t)
  {
    if (!write_flow_regime_diagnostics)
      return;
    const auto maxima = maximum_mach_numbers(state);
    collective_table_action(mpi_communicator_, [&]() {
      if (this_mpi_process == 0 && !output_flow_regime_csv_file.empty())
        {
          if (!flow_regime_log.is_open())
            {
              flow_regime_log.open(
                prepare_table_path(output_directory,
                                   output_flow_regime_csv_file),
                {{"time_s", ColumnType::real},
                 {"vessel_id", ColumnType::integer},
                 {"max_abs_U_over_c", ColumnType::real}});
            }
          for (const auto &[id, peak] : maxima)
            if (flow_regime_log.is_hdf5())
              write_table_row(flow_regime_log, t, id, peak);
            else
              flow_regime_log.csv_stream() << std::setprecision(17) << t << ','
                                           << id << ',' << peak << '\n';
          flow_regime_log.flush();
        }
    });
    for (const auto &[id, peak] : maxima)
      {
        if (peak >= mach_warning_threshold)
          {
            if (mach_warning_active.insert(id).second)
              pcout << "WARNING: vessel " << id << " reaches |U|/c=" << peak
                    << " at t=" << t
                    << "; subsonic trace equations approach a sonic fold.\n";
          }
        else
          mach_warning_active.erase(id);
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::initialize_iterative_preconditioner(
    IterativePreconditioner &preconditioner,
    const MatrixType        &matrix) const
  {
#ifdef METRIC_FLOW_X_WITH_PETSC
    preconditioner.initialize(matrix);
    // A local DAE block may have zero pivots even when the global matrix is
    // invertible. Shift the local ILU factors, without changing the operator.
    const auto check = [](const PetscErrorCode error) {
      AssertThrow(error == 0,
                  ExcMessage("PETSc preconditioner setup error " +
                             std::to_string(error)));
    };
    const PC     pc            = preconditioner.get_pc();
    PetscBool    explicit_type = PETSC_FALSE;
    const char  *prefix        = nullptr;
    PetscOptions options       = nullptr;
    check(
      PetscObjectGetOptionsPrefix(reinterpret_cast<PetscObject>(pc), &prefix));
    check(PetscObjectGetOptions(reinterpret_cast<PetscObject>(pc), &options));
    check(PetscOptionsHasName(options, prefix, "-pc_type", &explicit_type));
    if (!explicit_type && n_mpi_processes > 1)
      {
        // A rank-local DAE block can be singular even when the global
        // Jacobian is invertible. Include neighboring equations before ILU.
        check(PCSetType(pc, PCASM));
        check(PCASMSetOverlap(pc, 1));
        check(PCSetFromOptions(pc));
      }
    PCType type;
    check(PCGetType(pc, &type));
    const std::string name(type);
    if (name != PCBJACOBI && name != PCASM)
      return; // Respect a different preconditioner explicitly selected by PETSc
              // options.
    check(PCSetUp(pc));
    PetscInt count;
    KSP     *subsolvers;
    if (name == PCASM)
      check(PCASMGetSubKSP(pc, &count, nullptr, &subsolvers));
    else
      check(PCBJacobiGetSubKSP(pc, &count, nullptr, &subsolvers));
    for (PetscInt i = 0; i < count; ++i)
      {
        PC subpc;
        check(KSPGetPC(subsolvers[i], &subpc));
        check(PCGetType(subpc, &type));
        if (std::string(type) == PCILU || std::string(type) == PCLU)
          {
            Mat      local_matrix;
            PetscInt rows, columns;
            check(KSPGetOperators(subsolvers[i], nullptr, &local_matrix));
            check(MatGetSize(local_matrix, &rows, &columns));
            if (rows == 0 && columns == 0)
              {
                // PETSc 3.19 ILU symbolic factorization divides by zero when
                // computing fill ratios for empty subdomains. Their action is
                // already empty: no factorization or shift is needed.
                check(PCSetType(subpc, PCNONE));
                continue;
              }
            check(PCFactorSetShiftType(subpc, MAT_SHIFT_NONZERO));
            // A near-zero shift can leave singular local DAE blocks with
            // enormous inverse entries and cause GMRES breakdown.
            check(PCFactorSetShiftAmount(subpc, 1e-5));
            // The coupled vessel equations need fill beyond their original
            // sparsity pattern for a useful local approximation.
            if (n_mpi_processes > 1 && std::string(type) == PCILU)
              check(PCFactorSetLevels(subpc, 1));
            check(PCSetFromOptions(subpc));
          }
      }
#else
    // Shift only the local ILU factors: algebraic DAE rows can have zero
    // diagonal entries even when the global Jacobian is invertible.
    typename IterativePreconditioner::AdditionalData data;
    data.ilu_atol = 1e-5;
    data.ilu_fill = n_mpi_processes > 1 ? 1 : 0;
    data.overlap  = 1;
    preconditioner.initialize(matrix, data);
#endif
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::reinit_state(VectorType &state) const
  {
    state.reinit(locally_owned_dofs_, mpi_communicator_);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::initialize_state(VectorType  &state,
                                                   const double t0)
  {
    reinit_state(state);
    compute_initial_solution(state, t0);
    initialize_trace_unknowns(state, t0);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::initialize_state_derivative(
    VectorType &state_dot,
    const double /*t0*/) const
  {
    reinit_state(state_dot);
    state_dot = 0.0;
  }

  template <int dim, int spacedim>
  parallel::fullydistributed::Triangulation<dim, spacedim> &
  BloodFlowSystem<dim, spacedim>::triangulation()
  {
    return triangulation_;
  }

  template <int dim, int spacedim>
  const parallel::fullydistributed::Triangulation<dim, spacedim> &
  BloodFlowSystem<dim, spacedim>::triangulation() const
  {
    return triangulation_;
  }

  template <int dim, int spacedim>
  const DoFHandler<dim, spacedim> &
  BloodFlowSystem<dim, spacedim>::dof_handler() const
  {
    return dof_handler_;
  }

  template <int dim, int spacedim>
  const FiniteElement<dim, spacedim> &
  BloodFlowSystem<dim, spacedim>::finite_element() const
  {
    AssertThrow(fe_collection_.size() != 0,
                ExcMessage("BloodFlowSystem is not set up."));
    return fe_collection_[0];
  }

  template <int dim, int spacedim>
  const AffineConstraints<double> &
  BloodFlowSystem<dim, spacedim>::constraints() const
  {
    return constraints_;
  }

  template <int dim, int spacedim>
  MPI_Comm
  BloodFlowSystem<dim, spacedim>::mpi_communicator() const
  {
    return mpi_communicator_;
  }

  template <int dim, int spacedim>
  const IndexSet &
  BloodFlowSystem<dim, spacedim>::locally_owned_dofs() const
  {
    return locally_owned_dofs_;
  }

  template <int dim, int spacedim>
  const IndexSet &
  BloodFlowSystem<dim, spacedim>::locally_relevant_dofs() const
  {
    return locally_relevant_dofs_;
  }

  template <int dim, int spacedim>
  const IndexSet &
  BloodFlowSystem<dim, spacedim>::differential_dofs() const
  {
    return differential_dofs_;
  }

  template <int dim, int spacedim>
  const IndexSet &
  BloodFlowSystem<dim, spacedim>::algebraic_dofs() const
  {
    return algebraic_dofs_;
  }

  template <int dim, int spacedim>
  const IndexSet &
  BloodFlowSystem<dim, spacedim>::component_dofs(
    const Component component) const
  {
    return component_dofs_[static_cast<unsigned int>(component)];
  }

  template <int dim, int spacedim>
  FEValuesExtractors::Scalar
  BloodFlowSystem<dim, spacedim>::area_extractor() const
  {
    return FEValuesExtractors::Scalar(0);
  }

  template <int dim, int spacedim>
  FEValuesExtractors::Scalar
  BloodFlowSystem<dim, spacedim>::velocity_extractor() const
  {
    return FEValuesExtractors::Scalar(1);
  }

  // ============================================================================
  // create_triangulation
  //
  // Every rank reads the VTK file and builds the coarse mesh serially, then
  // partitions it and keeps only its own part plus a ghost layer.  For a 1-D
  // network the coarse mesh and the per-vessel data are small; what has to
  // scale is the refined mesh, and that is what the fully distributed
  // Triangulation stores.  If the coarse mesh ever stops fitting in one rank's
  // memory, this is the function to replace with
  // create_description_from_triangulation_in_groups().
  // ============================================================================
  template <int dim, int spacedim>
  std::map<types::boundary_id,
           typename BloodFlowSystem<dim, spacedim>::RCRPhysics>
  BloodFlowSystem<dim, spacedim>::read_terminal_parameters(
    const std::set<types::boundary_id> &terminal_ids) const
  {
    const auto validate = [](const RCRPhysics &rcr) {
      AssertThrow(
        std::isfinite(rcr.R1) && std::isfinite(rcr.R2) &&
          std::isfinite(rcr.C) && std::isfinite(rcr.P_out) && rcr.R1 >= 0.0 &&
          rcr.R2 >= 0.0 && rcr.C >= 0.0 && rcr.R1 + rcr.R2 > 0.0 &&
          std::isfinite(rcr.R1 + rcr.R2) && (rcr.C == 0.0 || rcr.R2 > 0.0),
        ExcMessage(
          "Terminal RCR values must be finite, resistances and compliance nonnegative, total resistance positive, and R2 positive when C > 0."));
    };
    RCRPhysics defaults;
    defaults.R1    = default_terminal_r1;
    defaults.R2    = default_terminal_r2;
    defaults.C     = default_terminal_c;
    defaults.P_out = default_terminal_p_out;
    validate(defaults);
    std::map<types::boundary_id, RCRPhysics> result;
    for (const auto id : terminal_ids)
      {
        auto value  = defaults;
        value.label = "boundary_" + std::to_string(id);
        result.emplace(id, value);
      }
    if (terminal_parameters_csv_file.empty())
      return result;
    rapidcsv::SeparatorParams separators(',', true);
    separators.mQuotedLinebreaks = true;
    const auto csv     = internal::read_table(terminal_parameters_csv_file,
                                              {{"boundary_id", ColumnType::integer},
                                               {"R1", ColumnType::real, true},
                                               {"R2", ColumnType::real, true},
                                               {"C", ColumnType::real, true},
                                               {"label", ColumnType::text, true}},
                                          separators);
    const auto columns = csv.GetColumnNames();
    std::set<std::string> column_names;
    for (const auto &name : columns)
      AssertThrow(!name.empty() && column_names.insert(name).second,
                  ExcMessage(
                    "Terminal CSV column names must be nonempty and unique."));
    AssertThrow(csv.GetColumnIdx("boundary_id") >= 0,
                ExcMessage("Terminal CSV requires a boundary_id column."));
    AssertThrow(
      csv.GetColumnIdx("R1") >= 0 || csv.GetColumnIdx("R2") >= 0 ||
        csv.GetColumnIdx("C") >= 0 || csv.GetColumnIdx("label") >= 0,
      ExcMessage(
        "Terminal CSV requires at least one of R1, R2, C or label; other columns are ignored."));
    const auto parse_value = [](const std::string &text, double &value) {
      std::size_t consumed = 0;
      value                = std::stod(text, &consumed);
      AssertThrow(consumed == text.size(),
                  ExcMessage("Invalid terminal CSV numeric value: " + text));
    };
    std::set<types::boundary_id> seen;
    for (std::size_t row = 0; row < csv.GetRowCount(); ++row)
      {
        const std::string context =
          "Malformed terminal CSV row " + std::to_string(row + 2);
        AssertThrow(csv.GetRow<std::string>(row).size() == columns.size(),
                    ExcMessage(context));
        const auto id_text = csv.GetCell<std::string>("boundary_id", row);
        AssertThrow(
          !id_text.empty() &&
            std::all_of(id_text.begin(),
                        id_text.end(),
                        [](const char c) { return c >= '0' && c <= '9'; }),
          ExcMessage(context + ": boundary_id must be an unsigned integer"));
        const auto raw_id = csv.GetCell<unsigned long long>("boundary_id", row);
        AssertThrow(raw_id <= std::numeric_limits<types::boundary_id>::max(),
                    ExcMessage(context + ": boundary_id is out of range"));
        RCRPhysics value          = defaults;
        const auto override_value = [&](const std::string &name,
                                        double            &target) {
          if (csv.GetColumnIdx(name) >= 0 &&
              !csv.GetCell<std::string>(name, row).empty())
            target = csv.GetCell<double>(name, row, parse_value);
        };
        override_value("R1", value.R1);
        override_value("R2", value.R2);
        override_value("C", value.C);
        const auto id = static_cast<types::boundary_id>(raw_id);
        AssertThrow(result.count(id) != 0,
                    ExcMessage(
                      "Terminal CSV references non-terminal boundary ID " +
                      std::to_string(id)));
        AssertThrow(seen.insert(id).second,
                    ExcMessage("Duplicate boundary ID in terminal CSV: " +
                               std::to_string(id)));
        value.label = result.at(id).label;
        if (csv.GetColumnIdx("label") >= 0 &&
            !csv.GetCell<std::string>("label", row).empty())
          value.label = csv.GetCell<std::string>("label", row);
        validate(value);
        result.at(id) = value;
      }
    return result;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::create_triangulation()
  {
    create_triangulation(MeshInitializer{});
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::create_triangulation(
    const MeshInitializer &initialize_mesh)
  {
    validate_minimum_positive_area();
    AssertThrow(triangulation_.n_global_active_cells() == 0,
                ExcMessage(
                  "Cannot initialize an already populated flow mesh."));
    TimerOutput::Scope timer(computing_timer, "create_triangulation");

    Triangulation<dim, spacedim> serial_triangulation;

    VTKUtils::Reader vtk(vtk_file_path);
    vtk.read_vtk(serial_triangulation, false);
    if (verbosity > 0)
      pcout << "Coarse cells = " << serial_triangulation.n_active_cells()
            << std::endl;

    vtk.read_cell_data("vessel_id", cell_vessel_ids);
    vtk.read_cell_data("a0", cell_a0);
    vtk.read_cell_data("a_d", cell_a_d);
    vtk.read_cell_data("E", cell_E);
    vtk.read_cell_data("h_wall", cell_h_wall);
    vtk.read_cell_data("p_d", cell_p_d);
    vtk.read_cell_data("p0", cell_p0);
    vtk.read_cell_data("L", cell_L);
    vtk.read_cell_data("r_d", cell_r_d);

    cell_viscosity.reinit(0);
    if (vtk.has_cell_data("viscosity"))
      {
        vtk.read_cell_data("viscosity", cell_viscosity);
        AssertThrow(cell_viscosity.size() == cell_vessel_ids.size(),
                    ExcMessage(
                      "viscosity must contain one value per VTK cell."));
        std::map<unsigned int, double> seen;
        for (unsigned int i = 0; i < cell_viscosity.size(); ++i)
          {
            const double value = cell_viscosity[i];
            AssertThrow(std::isfinite(value) && value >= 0.,
                        ExcMessage(
                          "VTK viscosity must be finite and nonnegative."));
            const auto [it, inserted] = seen.emplace(cell_vessel_ids[i], value);
            AssertThrow(
              inserted || it->second == value,
              ExcMessage("viscosity differs between cells sharing vessel_id."));
          }
      }

    if (write_flow_regime_diagnostics)
      for (unsigned int i = 0; i < cell_a_d.size(); ++i)
        {
          const double from_radius = numbers::PI * cell_r_d[i] * cell_r_d[i];
          if (std::abs(cell_a_d[i] - from_radius) > 0.02 * from_radius)
            pcout << "WARNING: vessel " << cell_vessel_ids[i]
                  << " has a_d inconsistent with pi*r_d^2 by more than 2%.\n";
        }


    // Missing taper arrays are optional; malformed arrays still report errors.
    cell_r_in.reinit(0);
    cell_r_out.reinit(0);
    if (vtk.has_cell_data("r_in"))
      vtk.read_cell_data("r_in", cell_r_in);
    if (vtk.has_cell_data("r_out"))
      vtk.read_cell_data("r_out", cell_r_out);

    if (terminal_parameter_source == "VTK")
      {
        vtk.read_vertex_data("R1", point_R1);
        vtk.read_vertex_data("R2", point_R2);
        vtk.read_vertex_data("C", point_C);
        vtk.read_vertex_data("P_out", point_P_out);
      }
    vtk.read_vertex_data("boundary_id", point_boundary_id);

    std::vector<unsigned int> vertex_degree(serial_triangulation.n_vertices(),
                                            0);
    for (const auto &cell : serial_triangulation.active_cell_iterators())
      for (const auto vertex : cell->vertex_indices())
        ++vertex_degree[cell->vertex_index(vertex)];

    // Material IDs + boundary IDs from VTK.  These are attributes of the coarse
    // cells and are inherited by their children through refinement and carried
    // into the distributed description, so they are available on every rank
    // afterwards without any communication.
    {
      unsigned int cell_idx = 0;
      for (auto &cell : serial_triangulation.active_cell_iterators())
        {
          cell->set_material_id(
            static_cast<unsigned int>(cell_vessel_ids[cell_idx]));
          for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
            if (cell->face(f)->at_boundary())
              {
                const unsigned int v = cell->face(f)->vertex_index(0);
                cell->face(f)->set_boundary_id(
                  static_cast<types::boundary_id>(point_boundary_id[v]));
              }
          ++cell_idx;
        }
    }

    sealed_terminal_ids.clear();
    // RCR map, keyed by boundary id: global data, identical on every rank
    // because every rank reads the same file.
    if (terminal_parameter_source == "Parameters")
      {
        std::set<types::boundary_id> terminals;
        for (const auto &cell : serial_triangulation.active_cell_iterators())
          for (const auto face : cell->face_indices())
            if (cell->face(face)->at_boundary() &&
                vertex_degree[cell->face(face)->vertex_index(0)] == 1)
              {
                const auto id = cell->face(face)->boundary_id();
                if (id != 0)
                  AssertThrow(terminals.insert(id).second,
                              ExcMessage(
                                "Duplicate terminal boundary ID in mesh."));
              }
        rcr_map = read_terminal_parameters(terminals);
      }
    else
      {
        rcr_map.clear();
        for (const auto &cell : serial_triangulation.active_cell_iterators())
          for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
            if (cell->face(f)->at_boundary())
              {
                const types::boundary_id bid = cell->face(f)->boundary_id();
                if (bid == 0)
                  continue; // inflow
                const unsigned int v = cell->face(f)->vertex_index(0);
                RCRPhysics         rcr;
                rcr.R1    = point_R1[v];
                rcr.R2    = point_R2[v];
                rcr.C     = point_C[v];
                rcr.P_out = point_P_out[v];
                rcr.label = "boundary_" + std::to_string(bid);
                if (rcr.R2 > 0.0)
                  rcr_map[bid] = rcr;
              }
      }


    // Preserve the coarse hydraulic graph before refinement/partitioning.
    // File vertex identities distinguish coincident, disconnected vertices.
    initial_graph_points_.clear();
    std::map<unsigned int, unsigned int> graph_vertex_number;
    for (const auto &cell : serial_triangulation.active_cell_iterators())
      for (const auto f : cell->vertex_indices())
        if (graph_vertex_number
              .emplace(cell->vertex_index(f), initial_graph_points_.size())
              .second)
          initial_graph_points_.push_back(cell->vertex(f));
    initial_graph_cells_.clear();
    initial_graph_boundaries_.clear();
    for (const auto &cell : serial_triangulation.active_cell_iterators())
      {
        initial_graph_cells_.emplace(
          cell->id().get_coarse_cell_id(),
          InitialGraphCell{graph_vertex_number.at(cell->vertex_index(0)),
                           graph_vertex_number.at(cell->vertex_index(1)),
                           cell->material_id()});
        for (const auto f : cell->face_indices())
          if (vertex_degree[cell->vertex_index(f)] == 1)
            initial_graph_boundaries_.emplace(graph_vertex_number.at(
                                                cell->vertex_index(f)),
                                              cell->face(f)->boundary_id());
      }

    vessel_terminals.clear();
    for (const auto &cell : serial_triangulation.active_cell_iterators())
      for (const auto face : cell->face_indices())
        if (cell->face(face)->at_boundary() &&
            vertex_degree[cell->face(face)->vertex_index(0)] == 1)
          {
            const auto id = cell->face(face)->boundary_id();
            if (id != 0 && rcr_map.count(id))
              vessel_terminals[cell->material_id()].insert(id);
          }

    if (initialize_mesh)
      {
        initialize_mesh(serial_triangulation, n_global_refinements);
        AssertThrow(triangulation_.n_global_active_cells() > 0,
                    ExcMessage(
                      "The mesh initializer must populate the flow mesh."));
      }
    else
      {
        serial_triangulation.refine_global(n_global_refinements);
        if (outlet_type == "RCR")
          {
            for (const auto &cell :
                 serial_triangulation.active_cell_iterators())
              {
                unsigned int capacitors = 0;
                for (const auto f : cell->face_indices())
                  if (cell->face(f)->at_boundary())
                    {
                      const auto bid = cell->face(f)->boundary_id();
                      if (bid != 0 && rcr_map.count(bid) &&
                          rcr_map.at(bid).C > 0.)
                        ++capacitors;
                    }
                if (capacitors > 1)
                  cell->set_refine_flag();
              }
            serial_triangulation.execute_coarsening_and_refinement();
          }


        if (mesh_partitioning == "graph")
          partition_vessels(serial_triangulation);
        else
          GridTools::partition_triangulation_zorder(n_mpi_processes,
                                                    serial_triangulation);

        const auto description = TriangulationDescription::Utilities::
          create_description_from_triangulation(serial_triangulation,
                                                mpi_communicator_);

        triangulation_.create_triangulation(description);
      }
    if (verbosity > 0)
      pcout << "Global active cells = "
            << triangulation_.n_global_active_cells() << std::endl;
    if (verbosity > 0)
      {
        const std::vector<unsigned int> owned =
          Utilities::MPI::gather(mpi_communicator_,
                                 triangulation_.n_locally_owned_active_cells());
        if (this_mpi_process == 0)
          for (unsigned int r = 0; r < owned.size(); ++r)
            pcout << "  rank " << r << " owns " << owned[r] << " cells"
                  << std::endl;
      }
  }

  // ============================================================================
  // build_global_vessel_data
  //
  // vessel_map and rcr_map describe the network, not the local part of it: a
  // rank needs the pressure law of every vessel whose cells it can see, and
  // compute_a_d_local() interpolates between a vessel's *global* end radii.  So
  // vessel_map comes from the replicated VTK arrays and the arc-length bounds
  // are reduced over the communicator.  Without the reduction a tapered vessel
  // split across two ranks would get a different a_d on each side of the cut.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_global_vessel_data()
  {
    TimerOutput::Scope timer(computing_timer, "build_global_vessel_data");

    if (!in_memory_physics)
      {
        vessel_map.clear();

        for (unsigned int i = 0; i < cell_vessel_ids.size(); ++i)
          {
            const unsigned int vid =
              static_cast<unsigned int>(cell_vessel_ids[i]);
            if (vessel_map.count(vid))
              continue;

            const unsigned int       data_index = vid;
            VesselPhysicalProperties vp;
            vp.a0     = cell_a0[data_index];
            vp.E      = cell_E[data_index];
            vp.h_wall = cell_h_wall[data_index];
            vp.p_d    = cell_p_d[data_index];
            vp.p0     = cell_p0[data_index];
            vp.a_d    = cell_a_d[data_index];
            vp.L      = cell_L[data_index];
            vp.dynamic_viscosity =
              cell_viscosity.size() ? cell_viscosity[data_index] : viscosity;
            vp.r_d = cell_r_d[data_index];
            vp.r_in =
              (cell_r_in.size() > data_index) ? cell_r_in[data_index] : 0.0;
            vp.r_out =
              (cell_r_out.size() > data_index) ? cell_r_out[data_index] : 0.0;
            vp.beta_p       = compute_beta_p(vp.E, vp.h_wall);
            vessel_map[vid] = vp;
          }
      }
    const unsigned int n_vid =
      vessel_map.empty() ? 1 : vessel_map.rbegin()->first + 1;

    // Arc-length bounds: local extrema first, then a global min/max so that
    // every rank ends up with the same [s_min, s_max] per vessel.
    std::vector<double> s_min(n_vid, std::numeric_limits<double>::max());
    std::vector<double> s_max(n_vid, std::numeric_limits<double>::lowest());

    for (const auto &cell : triangulation_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;

        const unsigned int vid = cell->material_id();

        const Tensor<1, spacedim> d_hat =
          (cell->vertex(1) - cell->vertex(0)) /
          cell->vertex(1).distance(cell->vertex(0));

        const double s0 = cell->vertex(0) * d_hat;
        const double s1 = cell->vertex(1) * d_hat;

        s_min[vid] = std::min(s_min[vid], std::min(s0, s1));
        s_max[vid] = std::max(s_max[vid], std::max(s0, s1));
      }

    std::vector<double> global_s_min(n_vid);
    std::vector<double> global_s_max(n_vid);

    MPI_Allreduce(s_min.data(),
                  global_s_min.data(),
                  n_vid,
                  MPI_DOUBLE,
                  MPI_MIN,
                  mpi_communicator_);

    MPI_Allreduce(s_max.data(),
                  global_s_max.data(),
                  n_vid,
                  MPI_DOUBLE,
                  MPI_MAX,
                  mpi_communicator_);

    s_min.swap(global_s_min);
    s_max.swap(global_s_max);
    vessel_s_bounds.clear();
    for (const auto &[vid, vp] : vessel_map)
      {
        (void)vp;
        if (s_min[vid] <= s_max[vid])
          vessel_s_bounds[vid] = std::make_pair(s_min[vid], s_max[vid]);
      }
    build_vessel_tables();

    // Both boundary tables are replicated, so their union needs no reduction.
    terminal_boundary_ids = sealed_terminal_ids;
    for (const auto &[bid, rcr] : rcr_map)
      {
        (void)rcr;
        terminal_boundary_ids.insert(bid);
      }

    if (verbosity > 0)
      {
        pcout << "\n=== vessel arc lengths ===\n  vid   L[mm]\n";
        for (const auto &[vid, b] : vessel_s_bounds)
          pcout << "  " << std::setw(3) << vid << "   " << std::setw(10)
                << (b.second - b.first) * 1000.0 << "\n";
      }
  }

  // ============================================================================
  // detect_junctions
  //
  // Runs over the locally relevant cells (owned + ghost).  The ghost layer is
  // vertex-adjacent, so a rank owning any cell incident to a junction vertex
  // also stores every other cell incident to it: the JunctionInfo it builds is
  // complete, and no rank ever sees a partial junction.
  //
  // The half-faces are sorted by (CellId, face_no) so that every rank that sees
  // a junction orders its vessels identically.  That matters because the row of
  // each junction equation is chosen by position in this list -- without the
  // sort, two ranks could disagree about which row carries mass conservation.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::detect_junctions()
  {
    TimerOutput::Scope timer(computing_timer, "detect_junctions");

    junctions.clear();
    all_junction_faces.clear();

    // vertex -> list of (cell, local_face_no) pairs
    std::map<unsigned int,
             std::vector<std::pair<
               typename DoFHandler<dim, spacedim>::active_cell_iterator,
               unsigned int>>>
      vertex_to_half_faces;

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (cell->is_artificial())
          continue;

        for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v)
          vertex_to_half_faces[cell->vertex_index(v)].emplace_back(cell, v);
      }

    unsigned int n_local_junctions = 0;

    for (auto &[v_idx, half_faces] : vertex_to_half_faces)
      {
        std::sort(half_faces.begin(),
                  half_faces.end(),
                  [](const auto &a, const auto &b) {
                    if (a.first->id() != b.first->id())
                      return a.first->id() < b.first->id();
                    return a.second < b.second;
                  });

        const std::size_t n_inc = half_faces.size();

        // Classify by how many cells meet at the vertex:
        //   n_inc == 1                    -> boundary (inlet / terminal).
        //   n_inc == 2, same vessel id    -> ordinary interior face.
        //   n_inc == 2, different ids     -> two vessels joined end to end, an
        //                                    in-line connection, treated as a
        //                                    2-way junction.
        //   n_inc >= 3                    -> junction.
        if (n_inc == 1)
          continue;

        if (n_inc == 2)
          {
            const unsigned int vid_a = half_faces[0].first->material_id();
            const unsigned int vid_b = half_faces[1].first->material_id();
            if (vid_a == vid_b)
              continue;

            if (unify_two_way_junctions)
              {
                if (two_way_pressure_laws_match(vid_a, vid_b))
                  {
                    // Same p(A) on both sides: the K=2 junction conditions
                    // reduce to a single unique trace pair.  Demote to an
                    // interior face, handled by
                    // assemble_trace_interior_equations() plus the continuity
                    // rows like every other valence-<=2 face.
                    continue;
                  }
                pcout
                  << "WARNING: 2-way node between vessels " << vid_a << " and "
                  << vid_b
                  << " has differing pressure laws; keeping the per-vessel\n"
                     "         junction equations (a unique trace there "
                     "would violate total-pressure continuity).\n";
              }
          }

        JunctionInfo J;
        J.location = triangulation_.get_vertices()[v_idx];

        for (const auto &[cell, local_face] : half_faces)
          {
            JunctionHalfFace jhf;
            jhf.cell        = cell;
            jhf.face_no     = local_face;
            jhf.orientation = (local_face == 1) ? 1 : -1;

            J.half_faces.push_back(jhf);
            all_junction_faces.emplace(cell->id(), local_face);
          }

        junctions.push_back(std::move(J));
        ++n_local_junctions;
      }

    const unsigned int n_global_junctions =
      Utilities::MPI::sum(n_local_junctions, mpi_communicator_);
    if (verbosity > 0)
      pcout
        << "Detected " << n_global_junctions
        << " junction half-face groups (counting each junction once per rank "
           "that touches it)."
        << std::endl;
  }

  // ============================================================================
  // canonical_face_key
  //
  // Interior face: key = the half-face whose cell has the smaller CellId.
  // Boundary / junction face: key = the unique owning cell.
  //
  // CellId ordering does not depend on the partition, so all ranks agree on the
  // canonical side of a face that straddles a subdomain boundary.
  // ============================================================================
  template <int dim, int spacedim>
  std::pair<CellId, unsigned int>
  BloodFlowSystem<dim, spacedim>::canonical_face_key(
    const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
    const unsigned int face_no) const
  {
    if (cell->face(face_no)->at_boundary() ||
        is_junction_face(cell->id(), face_no))
      return {cell->id(), face_no};

    const auto        &nb         = cell->neighbor(face_no);
    const unsigned int nb_face_no = cell->neighbor_of_neighbor(face_no);

    if (cell->id() < nb->id())
      return {cell->id(), face_no};

    return {nb->id(), nb_face_no};
  }

  // ============================================================================
  // build_face_dof_map
  //
  // Records, for every face this rank can reach from one of its locally owned
  // cells, which (A_hat, U_hat) pair is the canonical one.  The indices come
  // straight out of the FESystem, so this map answers "which DoF" and never
  // "whose DoF" -- ownership is read off locally_owned_dofs_ at the point of
  // use.
  //
  // Both sides of an interior face are locally relevant (the ghost layer is
  // vertex-adjacent), so the canonical indices can always be looked up, even
  // when the canonical cell belongs to another rank.
  //
  // The non-canonical side of an ordinary interior face is a duplicate: this
  // rank owns its two rows whenever it owns that cell, regardless of who owns
  // the canonical side, and ties them down with the continuity rows.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_face_dof_map()
  {
    TimerOutput::Scope timer(computing_timer, "build_face_dof_map");

    face_dof_map.clear();
    trace_continuity_pairs.clear();
    interior_faces.clear();
    boundary_faces.clear();

    std::vector<types::global_dof_index> ldofs(
      fe_collection_.max_dofs_per_cell());
    std::vector<types::global_dof_index> nb_dofs(
      fe_collection_.max_dofs_per_cell());

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!(cell->is_locally_owned()))
          continue;

        ldofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs);

        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            const auto key = canonical_face_key(cell, f);
            // if (cell->face(f)->at_boundary() || is_junction_face(cell->id(),
            // f))
            //   {
            //     std::cout << "Rank " << this_mpi_process
            //               << " inserting junction key " << key.first << " "
            //               << key.second << " owned=" <<
            //               cell->is_locally_owned()
            //               << " ghost=" << cell->is_ghost() << std::endl;
            //   }
            const auto [a_here, u_here] = face_trace_dofs(ldofs, f);

            const bool this_side_is_canonical = (key.first == cell->id());

            if (this_side_is_canonical)
              {
                face_dof_map[key] = FaceTraceDof{a_here, u_here};
              }
            else
              {
                // The canonical side is the neighbour, owned by this rank or a
                // ghost.  Either way its DoF indices are readable.
                const auto        &nb   = cell->neighbor(f);
                const unsigned int nb_f = cell->neighbor_of_neighbor(f);
                nb_dofs.resize(nb->get_fe().n_dofs_per_cell());
                nb->get_dof_indices(nb_dofs);
                const auto [a_canon, u_canon] = face_trace_dofs(nb_dofs, nb_f);

                face_dof_map[key] = FaceTraceDof{a_canon, u_canon};

                // This cell's own pair is the duplicate side.  Junction and
                // boundary half-faces are never duplicated: each is its own
                // canonical owner, so they never reach this branch.
                if (!cell->face(f)->at_boundary() &&
                    !is_junction_face(cell->id(), f))
                  trace_continuity_pairs.push_back(TraceContinuityPair{
                    a_here, u_here, a_canon, u_canon, cell, nb, f, nb_f});
              }
            if (cell->face(f)->at_boundary() &&
                !is_junction_face(cell->id(), f))
              {
                const auto &trace = face_dof_map.at(key);
                boundary_faces.push_back(
                  {cell, f, trace.a_hat_dof, trace.u_hat_dof});
              }
          }
      }

    std::set<FaceKey> processed;
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        for (const auto f : cell->face_indices())
          {
            if (cell->face(f)->at_boundary() || is_junction_face(cell->id(), f))
              continue;
            const auto key = canonical_face_key(cell, f);
            if (!processed.insert(key).second)
              continue;
            const auto &trace = face_dof_map.at(key);
            if (!dof_handler_.locally_owned_dofs().is_element(trace.a_hat_dof))
              continue;
            ldofs.resize(cell->get_fe().n_dofs_per_cell());
            cell->get_dof_indices(ldofs);
            const auto nb   = cell->neighbor(f);
            const auto nb_f = cell->neighbor_of_neighbor(f);
            nb_dofs.resize(nb->get_fe().n_dofs_per_cell());
            nb->get_dof_indices(nb_dofs);
            const auto here  = face_trace_dofs(ldofs, f);
            const auto there = face_trace_dofs(nb_dofs, nb_f);
            interior_faces.push_back({cell,
                                      nb,
                                      f,
                                      nb_f,
                                      trace,
                                      {here.first, here.second},
                                      {there.first, there.second}});
          }

    const types::global_dof_index n_pairs =
      Utilities::MPI::sum<types::global_dof_index>(
        trace_continuity_pairs.size(), mpi_communicator_);
    if (verbosity > 0)
      pcout << "Face DOF map: FE dofs = " << dof_handler_.n_dofs()
            << "  continuity pairs = " << n_pairs << std::endl;
  }

  // ==========================================================================
  // build_rcr_dof_map
  //
  // One pressure per terminal with C > 0, owned by the terminal cell's rank.
  // Component 4 supplies a native DoF on each capacitor terminal cell.
  // ==========================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_rcr_dof_map()
  {
    TimerOutput::Scope timer(computing_timer, "build_rcr_dof_map");

    rcr_pc_dof.clear();
    std::map<types::boundary_id, types::global_dof_index> local;
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned() && cell->active_fe_index() == 1)
        {
          std::vector<types::global_dof_index> indices(
            cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(indices);
          const auto pc =
            indices[cell->get_fe().component_to_system_index(4, 0)];
          for (const auto f : cell->face_indices())
            if (cell->face(f)->at_boundary())
              {
                const auto bid = cell->face(f)->boundary_id();
                if (rcr_map.count(bid) && bid != 0 && rcr_map.at(bid).C > 0.)
                  local.emplace(bid, pc);
              }
        }
    for (const auto &entries :
         Utilities::MPI::all_gather(mpi_communicator_, local))
      for (const auto &entry : entries)
        AssertThrow(
          rcr_pc_dof.insert(entry).second,
          ExcMessage(
            "Capacitor terminal must have exactly one incident cell."));
    n_total_dofs = dof_handler_.n_dofs();
    n_rcr_dofs   = rcr_pc_dof.size();
    rcr_dofs_owned =
      DoFTools::extract_dofs(dof_handler_,
                             ComponentMask({false, false, false, false, true}));
    AssertThrow(
      Utilities::MPI::sum<types::global_dof_index>(rcr_dofs_owned.n_elements(),
                                                   mpi_communicator_) ==
        n_rcr_dofs,
      ExcMessage(
        "Each capacitor needs a distinct terminal cell and boundary ID."));
    if (verbosity > 0)
      pcout << "RCR capacitor DOFs: n_rcr = " << n_rcr_dofs
            << "  n_total = " << n_total_dofs << std::endl;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::setup_terminal_connections()
  {
    terminal_links.clear();
    terminal_ports.clear();
    if (in_memory_physics ? input_terminal_connections.empty() :
                            terminal_connections_csv_file.empty())
      return;
    AssertThrow(
      outlet_type == "RCR",
      ExcMessage(
        "Terminal connections require RCR boundaries and elastic walls."));
    std::vector<TerminalConnection> connections = input_terminal_connections;
    if (!in_memory_physics)
      {
        const auto csv =
          internal::read_table(terminal_connections_csv_file,
                               {{"boundary0", ColumnType::integer},
                                {"boundary1", ColumnType::integer},
                                {"resistance", ColumnType::real}});
        for (const auto &column : {"boundary0", "boundary1", "resistance"})
          AssertThrow(csv.GetColumnIdx(column) >= 0,
                      ExcMessage("Terminal connections CSV requires column " +
                                 std::string(column)));
        for (size_t row = 0; row < csv.GetRowCount(); ++row)
          connections.push_back(
            {csv.GetCell<types::boundary_id>("boundary0", row),
             csv.GetCell<types::boundary_id>("boundary1", row),
             csv.GetCell<double>("resistance", row)});
      }
    std::set<std::pair<types::boundary_id, types::boundary_id>> pairs;
    for (size_t row = 0; row < connections.size(); ++row)
      {
        const auto   a          = connections[row].boundary0;
        const auto   b          = connections[row].boundary1;
        const double resistance = connections[row].resistance;
        AssertThrow(a != b && a != 0 && b != 0 && a != 255 && b != 255 &&
                      rcr_map.count(a) && rcr_map.count(b) &&
                      std::isfinite(resistance) && resistance > 0.,
                    ExcMessage("Invalid terminal connection at entry " +
                               std::to_string(row + 1)));
        AssertThrow(pairs.emplace(std::min(a, b), std::max(a, b)).second,
                    ExcMessage("Duplicate undirected terminal connection."));
        for (const auto bid : {a, b})
          AssertThrow(
            rcr_map.at(bid).C > 0. || rcr_map.at(bid).R1 == 0.,
            ExcMessage(
              "A connected terminal without a capacitor requires R1=0."));
        terminal_links[a].emplace_back(b, resistance);
        terminal_links[b].emplace_back(a, resistance);
      }
    std::map<types::boundary_id, TerminalPort> local;
    unsigned int                               repeated = 0;
    for (const auto &face : boundary_faces)
      {
        const auto bid = face.cell->face(face.face_no)->boundary_id();
        if (terminal_links.count(bid))
          if (!local
                 .emplace(bid,
                          TerminalPort{face.a_hat_dof,
                                       face.u_hat_dof,
                                       face.cell->material_id(),
                                       compute_a_d_at_face(face.cell,
                                                           face.face_no),
                                       face.face_no == 1 ? 1 : -1,
                                       face.cell->face(face.face_no)->vertex(0),
                                       face.cell->id()})
                 .second)
            repeated = 1;
      }
    AssertThrow(Utilities::MPI::max(repeated, mpi_communicator_) == 0,
                ExcMessage("Repeated connected terminal boundary ID."));
    for (const auto &ports :
         Utilities::MPI::all_gather(mpi_communicator_, local))
      for (const auto &[bid, port] : ports)
        AssertThrow(
          terminal_ports.emplace(bid, port).second,
          ExcMessage(
            "Connected terminal must have exactly one incident cell."));
    AssertThrow(
      terminal_ports.size() == terminal_links.size(),
      ExcMessage(
        "Every connected terminal must be a degree-one mesh endpoint."));
  }

  template <int dim, int spacedim>
  types::global_dof_index
  BloodFlowSystem<dim, spacedim>::terminal_pressure_dof(
    types::boundary_id bid) const
  {
    const auto it = rcr_pc_dof.find(bid);
    return it == rcr_pc_dof.end() ? terminal_ports.at(bid).area : it->second;
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::terminal_pressure_derivative(
    types::boundary_id bid,
    const VectorType  &y) const
  {
    if (rcr_pc_dof.count(bid))
      return 1.;
    const auto &port = terminal_ports.at(bid);
    return compute_pressure_derivative(std::max(y(port.area),
                                                minimum_positive_area_),
                                       port.vessel,
                                       port.reference_area);
  }

  template <int dim, int spacedim>
  std::map<types::boundary_id, double>
  BloodFlowSystem<dim, spacedim>::terminal_external_pressures(
    const double                    t,
    const ExternalPressureProvider *provider) const
  {
    if (terminal_ports.empty() ||
        (provider == nullptr && !external_pressure_provider))
      return {};
    std::map<types::boundary_id, double> local, result;
    std::string                          error;
    try
      {
        for (const auto &[bid, port] : terminal_ports)
          if (locally_owned_dofs_.is_element(port.area))
            {
              const double pressure =
                external_pressure({t, port.point, port.vessel, port.cell_id},
                                  provider);
              AssertThrow(std::isfinite(pressure),
                          ExcMessage(
                            "Nonfinite connected-terminal external pressure."));
              local.emplace(bid, pressure);
            }
      }
    catch (const std::exception &exception)
      {
        error = exception.what();
      }
    for (const auto &message :
         Utilities::MPI::all_gather(mpi_communicator_, error))
      AssertThrow(message.empty(), ExcMessage(message));
    // A field-backed provider need only evaluate cells visible on this rank.
    // Distant connected endpoints exchange their scalar pressure, not FE data.
    for (const auto &part :
         Utilities::MPI::all_gather(mpi_communicator_, local))
      result.insert(part.begin(), part.end());
    AssertDimension(result.size(), terminal_ports.size());
    return result;
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::terminal_pressure(
    types::boundary_id                          bid,
    const VectorType                           &y,
    const std::map<types::boundary_id, double> &external_pressures) const
  {
    const auto it = rcr_pc_dof.find(bid);
    if (it != rcr_pc_dof.end())
      return y(it->second);
    const auto &port = terminal_ports.at(bid);
    return compute_pressure_value(std::max(y(port.area),
                                           minimum_positive_area_),
                                  port.vessel,
                                  port.reference_area) +
           (external_pressures.empty() ? 0. : external_pressures.at(bid));
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_terminal_connection_sparsity(
    DynamicSparsityPattern &dsp)
  {
    for (const auto &face : boundary_faces)
      {
        const auto bid = face.cell->face(face.face_no)->boundary_id();
        if (!terminal_links.count(bid))
          continue;
        const auto row = terminal_pressure_dof(bid);
        for (const auto &[other, resistance] : terminal_links.at(bid))
          dsp.add(row, terminal_pressure_dof(other));
      }
  }

  // ============================================================================
  // update_ghosted_vectors
  //
  // The single point where the solver communicates during assembly: copy the
  // locally owned `y` into the ghosted read vector. Everything that
  // follows reads from these and writes only owned rows, so no assembly routine
  // needs a reduction of its own.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::update_ghosted_vectors(
    const VectorType &y) const
  {
    TimerOutput::Scope timer(computing_timer, "update_ghosted_vectors");


    y_relevant = y;
  }

  // ============================================================================
  // get_face_trace
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::get_face_trace(
    const VectorType                                               &y,
    const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
    const unsigned int                                              face_no,
    double                                                         &A_hat,
    double                                                         &U_hat) const
  {
    const auto key = canonical_face_key(cell, face_no);

    const auto it = face_dof_map.find(key);
    Assert(it != face_dof_map.end(),
           ExcMessage("Face not found in face_dof_map."));

    A_hat = y(it->second.a_hat_dof);
    U_hat = y(it->second.u_hat_dof);
  }

  template <int dim, int spacedim>
  typename BloodFlowSystem<dim, spacedim>::NumericalAreaFluxState
  BloodFlowSystem<dim, spacedim>::get_numerical_area_flux_state(
    const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
    const unsigned int                                              face_no,
    const VectorType                                               &y) const
  {
    AssertIndexRange(face_no, GeometryInfo<dim>::faces_per_cell);

    std::vector<types::global_dof_index> dofs(cell->get_fe().n_dofs_per_cell());
    cell->get_dof_indices(dofs);

    const GhostedReadAccess<VectorType> y_values(y);
    std::vector<double>                 local_values(dofs.size());
    for (unsigned int i = 0; i < dofs.size(); ++i)
      local_values[i] = y_values(dofs[i]);

    NumericalAreaFluxState state;
    std::tie(state.area_cell, state.velocity_cell) =
      cell_end_values(cell, face_no, local_values.data());

    const auto [area_trace_dof, velocity_trace_dof] =
      face_trace_dofs(dofs, face_no);
    Assert(area_trace_dof != numbers::invalid_dof_index &&
             velocity_trace_dof != numbers::invalid_dof_index,
           ExcInternalError());
    state.area_trace     = y_values(area_trace_dof);
    state.velocity_trace = y_values(velocity_trace_dof);
    state.bn             = face_no == 1 ? 1.0 : -1.0;
    state.vessel_id      = cell->material_id();
    state.a_d            = compute_a_d_at_face(cell, face_no);
    return state;
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::numerical_area_flux(
    const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
    const unsigned int                                              face_no,
    const VectorType                                               &y) const
  {
    const auto state = get_numerical_area_flux_state(cell, face_no, y);
    return numerical_flux(state.bn,
                          state.bn,
                          std::max(state.area_cell, minimum_positive_area_),
                          state.velocity_cell,
                          std::max(state.area_trace, minimum_positive_area_),
                          state.velocity_trace,
                          state.vessel_id,
                          state.vessel_id,
                          state.a_d,
                          state.a_d)[0];
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::numerical_area_flux_derivative(
    const typename DoFHandler<dim, spacedim>::active_cell_iterator &cell,
    const unsigned int                                              face_no,
    const VectorType                                               &y,
    double                                                          dA_cell,
    double                                                          dU_cell,
    double                                                          dA_trace,
    double dU_trace) const
  {
    const auto state = get_numerical_area_flux_state(cell, face_no, y);
    if (state.area_cell <= minimum_positive_area_)
      dA_cell = 0.0;
    if (state.area_trace <= minimum_positive_area_)
      dA_trace = 0.0;

    return numerical_flux_jac(state.bn,
                              state.bn,
                              std::max(state.area_cell, minimum_positive_area_),
                              state.velocity_cell,
                              std::max(state.area_trace,
                                       minimum_positive_area_),
                              state.velocity_trace,
                              dA_cell,
                              dU_cell,
                              dA_trace,
                              dU_trace,
                              state.vessel_id,
                              state.vessel_id,
                              state.a_d,
                              state.a_d)[0];
  }

  // ============================================================================
  // Sparsity
  //
  // Every builder below mirrors, one for one, the ownership guards used by the
  // matching assembly routine: a rank inserts a row into the pattern exactly
  // when it will later write that row.  Keeping the two in step is what allows
  // jacobian_matrix.reinit() to be given locally_owned_dofs_ as its row map.
  // ============================================================================

  // Cell rows: volume terms and the face flux against this cell's own trace.
  // The neighbour columns are kept so the pattern also covers the trace rows'
  // dependence on the two incident cells, assembled in build_trace_sparsity().
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_cell_sparsity(
    DynamicSparsityPattern &dsp)
  {
    std::vector<types::global_dof_index> ldofs(
      fe_collection_.max_dofs_per_cell());
    std::vector<types::global_dof_index> nb_dofs(
      fe_collection_.max_dofs_per_cell());

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;

        ldofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs);

        for (const auto i : ldofs)
          for (const auto j : ldofs)
            dsp.add(i, j);

        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            if (cell->face(f)->at_boundary())
              continue;

            nb_dofs.resize(cell->neighbor(f)->get_fe().n_dofs_per_cell());
            cell->neighbor(f)->get_dof_indices(nb_dofs);
            for (const auto i : ldofs)
              for (const auto j : nb_dofs)
                dsp.add(i, j);
          }
      }
  }

  // Cell mass couples only DoFs of the same differential component (area or
  // velocity). Keep this pattern separate from the full nonlinear Jacobian so
  // the cached derivative matrix does not reserve trace and junction entries.
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_cell_mass_sparsity(
    DynamicSparsityPattern &dsp)
  {
    std::vector<types::global_dof_index> indices(
      fe_collection_.max_dofs_per_cell());
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto &fe = cell->get_fe();
          indices.resize(fe.n_dofs_per_cell());
          cell->get_dof_indices(indices);
          for (unsigned int i = 0; i < indices.size(); ++i)
            if (const auto component = fe.system_to_component_index(i).first;
                component < 2)
              for (unsigned int j = 0; j < indices.size(); ++j)
                if (fe.system_to_component_index(j).first == component)
                  dsp.add(indices[i], indices[j]);
        }
  }

  // Trace rows of interior and boundary faces: coupled to their own pair and to
  // the cell DoFs on both sides of the face.
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_trace_sparsity(
    DynamicSparsityPattern &dsp)
  {
    std::vector<types::global_dof_index> cell_dofs(
      fe_collection_.max_dofs_per_cell());
    std::vector<types::global_dof_index> nb_dofs(
      fe_collection_.max_dofs_per_cell());

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;

        cell_dofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(cell_dofs);

        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            const auto it = face_dof_map.find(canonical_face_key(cell, f));
            if (it == face_dof_map.end())
              continue;

            const auto a_hat = it->second.a_hat_dof;
            const auto u_hat = it->second.u_hat_dof;

            // Rows belonging to a canonical side on another rank are that
            // rank's business.
            if (!locally_owned_dofs_.is_element(a_hat))
              continue;

            dsp.add(a_hat, a_hat);
            dsp.add(a_hat, u_hat);
            dsp.add(u_hat, a_hat);
            dsp.add(u_hat, u_hat);

            for (const auto ci : cell_dofs)
              {
                dsp.add(a_hat, ci);
                dsp.add(u_hat, ci);
              }

            if (!cell->face(f)->at_boundary())
              {
                nb_dofs.resize(cell->neighbor(f)->get_fe().n_dofs_per_cell());
                cell->neighbor(f)->get_dof_indices(nb_dofs);
                for (const auto ni : nb_dofs)
                  {
                    dsp.add(a_hat, ni);
                    dsp.add(u_hat, ni);
                  }
              }
          }
      }
  }

  // Junction rows: fully coupled among the 2K trace unknowns, plus the cell
  // DoFs feeding each vessel's Riemann invariant.
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_junction_sparsity(
    DynamicSparsityPattern &dsp)
  {
    std::vector<types::global_dof_index> cell_dofs(
      fe_collection_.max_dofs_per_cell());

    for (const auto &J : junctions)
      {
        const unsigned int K = J.n_vessels();

        std::vector<types::global_dof_index> a_row(K), u_row(K);
        std::vector<types::global_dof_index> ldofs(
          fe_collection_.max_dofs_per_cell());

        for (unsigned int i = 0; i < K; ++i)
          {
            ldofs.resize(J.half_faces[i].cell->get_fe().n_dofs_per_cell());
            J.half_faces[i].cell->get_dof_indices(ldofs);

            const auto [a_hat_dof, u_hat_dof] =
              face_trace_dofs(ldofs, J.half_faces[i].face_no);

            a_row[i] = a_hat_dof;
            u_row[i] = u_hat_dof;
          }
        for (unsigned int i = 0; i < K; ++i)
          for (const auto row : {a_row[i], u_row[i]})
            {
              if (!locally_owned_dofs_.is_element(row))
                continue;

              for (unsigned int j = 0; j < K; ++j)
                {
                  dsp.add(row, a_row[j]);
                  dsp.add(row, u_row[j]);

                  cell_dofs.resize(
                    J.half_faces[j].cell->get_fe().n_dofs_per_cell());
                  J.half_faces[j].cell->get_dof_indices(cell_dofs);
                  for (const auto cj : cell_dofs)
                    dsp.add(row, cj);
                }
            }
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_rcr_sparsity(
    DynamicSparsityPattern &dsp)
  {
    std::vector<types::global_dof_index> cell_dofs(
      fe_collection_.max_dofs_per_cell());

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;

        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            if (!cell->face(f)->at_boundary())
              continue;
            if (is_junction_face(cell->id(), f))
              continue;

            const auto pit = rcr_pc_dof.find(cell->face(f)->boundary_id());
            if (pit == rcr_pc_dof.end())
              continue;

            const auto it = face_dof_map.find(canonical_face_key(cell, f));
            if (it == face_dof_map.end())
              continue;

            const auto pc = pit->second;

            // Both the Pc row and the boundary trace rows are owned here: the
            // terminal face has this cell as its only neighbour.
            dsp.add(pc, pc);
            dsp.add(pc, it->second.a_hat_dof);
            dsp.add(pc, it->second.u_hat_dof);
            dsp.add(it->second.a_hat_dof, pc);
            cell_dofs.resize(cell->get_fe().n_dofs_per_cell());
            cell->get_dof_indices(cell_dofs);
            for (const auto dof : cell_dofs)
              dsp.add(pc, dof);
          }
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_trace_continuity_sparsity(
    DynamicSparsityPattern &dsp)
  {
    // The duplicate side is always a locally owned cell's own pair, so these
    // rows are owned by construction.
    for (const auto &p : trace_continuity_pairs)
      {
        for (const auto row : {p.a_dup, p.u_dup})
          for (const auto column : {p.a_dup, p.u_dup, p.a_canon, p.u_canon})
            dsp.add(row, column);
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_invariant_state_jacobian_matrix()
  {
    DynamicSparsityPattern dsp(n_total_dofs,
                               n_total_dofs,
                               locally_relevant_dofs_);
    using Entry =
      std::tuple<types::global_dof_index, types::global_dof_index, double>;
    std::vector<Entry> entries;
    const auto         add = [&](const types::global_dof_index row,
                         const types::global_dof_index column,
                         const double                  value) {
      if (value == 0.)
        return;
      dsp.add(row, column);
      entries.emplace_back(row, column, value);
    };

    const FEValuesExtractors::Scalar     velocity_extractor(1);
    const QGauss<dim - 1>                quad_face(1);
    hp::FEFaceValues<dim, spacedim>      hp_fef(fe_collection_,
                                           hp::QCollection<dim - 1>(quad_face),
                                           update_values);
    std::vector<types::global_dof_index> ldofs(
      fe_collection_.max_dofs_per_cell());

    // These are the state-independent parts of the boundary equations. Keep
    // only their global sparse entries; local FE values are temporary scratch.
    for (const auto &face : boundary_faces)
      {
        const auto        &cell  = face.cell;
        const unsigned int f     = face.face_no;
        const auto         bid   = cell->face(f)->boundary_id();
        const auto         a_row = face.a_hat_dof;
        const auto         u_row = face.u_hat_dof;

        if (outlet_type == "Dirichlet")
          {
            add(a_row, a_row, 1.0);
            add(u_row, u_row, 1.0);
            continue;
          }

        bool is_reflection = false;
        if (bid == 0 || sealed_terminal_ids.count(bid) ||
            terminal_links.count(bid) ||
            (outlet_type == "RCR" && rcr_map.count(bid) &&
             (rcr_map.at(bid).R1 > 0.0 || rcr_map.at(bid).R2 > 0.0)))
          add(u_row, u_row, 1.0);
        else
          {
            is_reflection = true;
            add(a_row, u_row, 1.0);
            add(u_row, u_row, 1.0);
          }

        if (bid != 0 && !sealed_terminal_ids.count(bid) &&
            terminal_links.count(bid) && !rcr_pc_dof.count(bid))
          {
            double conductance = 0.;
            for (const auto &[other, edge_resistance] : terminal_links.at(bid))
              {
                (void)other;
                conductance += 1. / edge_resistance;
              }
            const double resistance = 1. / conductance;
            for (const auto &[other, edge_resistance] : terminal_links.at(bid))
              if (rcr_pc_dof.count(other))
                add(a_row,
                    terminal_pressure_dof(other),
                    -resistance / edge_resistance);
          }

        hp_fef.reinit(cell, f);
        const auto &fef = hp_fef.get_present_fe_values();
        ldofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs);
        for (unsigned int j = 0; j < ldofs.size(); ++j)
          {
            const double phi_U = fef[velocity_extractor].value(j, 0);
            if (is_reflection)
              {
                add(a_row, ldofs[j], -phi_U);
                add(u_row, ldofs[j], reflection_coefficient * phi_U);
              }
            else
              add(u_row, ldofs[j], -phi_U);
          }
      }

    // Compatibility rows at junctions have one invariant +1 trace coefficient.
    std::vector<types::global_dof_index> cell_dofs(
      fe_collection_.max_dofs_per_cell());
    for (const auto &junction : junctions)
      {
        const unsigned int                   K = junction.n_vessels();
        std::vector<types::global_dof_index> a_row(K), u_row(K);
        for (unsigned int i = 0; i < K; ++i)
          {
            const auto &half_face = junction.half_faces[i];
            cell_dofs.resize(half_face.cell->get_fe().n_dofs_per_cell());
            half_face.cell->get_dof_indices(cell_dofs);
            const auto [a_dof, u_dof] =
              face_trace_dofs(cell_dofs, half_face.face_no);
            a_row[i] = a_dof;
            u_row[i] = u_dof;
          }

        for (unsigned int i = 0; i < K; ++i)
          {
            const auto row = (i == 0) ? u_row[K - 1] : a_row[i];
            if (!locally_owned_dofs_.is_element(row))
              continue;
            add(row, u_row[i], 1.0);

            const auto &half_face = junction.half_faces[i];
            hp_fef.reinit(half_face.cell, half_face.face_no);
            const auto &fef = hp_fef.get_present_fe_values();
            cell_dofs.resize(half_face.cell->get_fe().n_dofs_per_cell());
            half_face.cell->get_dof_indices(cell_dofs);
            for (unsigned int j = 0; j < cell_dofs.size(); ++j)
              add(row, cell_dofs[j], -fef[velocity_extractor].value(j, 0));
          }
      }

    // Capacitor rows also contain fixed discharge and pressure-coupling terms.
    for (const auto &face : boundary_faces)
      {
        const auto bid = face.cell->face(face.face_no)->boundary_id();
        const auto it  = rcr_pc_dof.find(bid);
        if (it == rcr_pc_dof.end())
          continue;
        const auto pc_dof   = it->second;
        double     diagonal = 0.0;
        if (terminal_links.count(bid))
          for (const auto &[other, resistance] : terminal_links.at(bid))
            {
              diagonal -= 1. / resistance;
              if (rcr_pc_dof.count(other))
                add(pc_dof, terminal_pressure_dof(other), 1. / resistance);
            }
        else
          diagonal = -1. / rcr_map.at(bid).R2;
        add(pc_dof, pc_dof, diagonal);
        add(face.a_hat_dof, pc_dof, -1.0);
      }

    SparsityTools::distribute_sparsity_pattern(dsp,
                                               locally_owned_dofs_,
                                               mpi_communicator_,
                                               locally_relevant_dofs_);
    invariant_state_jacobian_matrix_.reinit(locally_owned_dofs_,
                                            locally_owned_dofs_,
                                            dsp,
                                            mpi_communicator_);
    for (const auto &[row, column, value] : entries)
      invariant_state_jacobian_matrix_.add(row, column, value);
    invariant_state_jacobian_matrix_.compress(VectorOperation::add);
  }

  // ============================================================================
  // build_extended_sparsity_pattern
  //
  // The pattern is assembled locally over the relevant rows, exchanged with
  // SparsityTools::distribute_sparsity_pattern() so that each rank learns the
  // off-rank entries written into rows it owns, and then handed to the
  // matrices with locally_owned_dofs_ as the row map.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::ensure_linear_system_matrix()
  {
    if (!linear_system_matrix_is_initialized_)
      {
        linear_system_matrix.reinit(jacobian_matrix);
        linear_system_matrix_is_initialized_ = true;
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_extended_sparsity_pattern()
  {
    TimerOutput::Scope timer(computing_timer,
                             "build_extended_sparsity_pattern");
    derivative_jacobian_is_current_ = false;

    DynamicSparsityPattern dsp(n_total_dofs,
                               n_total_dofs,
                               locally_relevant_dofs_);

    build_cell_sparsity(dsp);
    build_trace_sparsity(dsp);
    build_junction_sparsity(dsp);
    build_rcr_sparsity(dsp);
    build_trace_continuity_sparsity(dsp);
    build_terminal_connection_sparsity(dsp);

    SparsityTools::distribute_sparsity_pattern(dsp,
                                               locally_owned_dofs_,
                                               mpi_communicator_,
                                               locally_relevant_dofs_);

    jacobian_matrix.reinit(locally_owned_dofs_,
                           locally_owned_dofs_,
                           dsp,
                           mpi_communicator_);
    if (state_jacobian_matrix_has_retained_owners())
      state_jacobian_matrix_ = std::make_shared<MatrixType>();
    state_jacobian_matrix_->reinit(locally_owned_dofs_,
                                   locally_owned_dofs_,
                                   dsp,
                                   mpi_communicator_);
    if (derivative_jacobian_matrix_has_retained_owners())
      derivative_jacobian_matrix_ = std::make_shared<MatrixType>();
    {
      DynamicSparsityPattern derivative_dsp(n_total_dofs,
                                            n_total_dofs,
                                            locally_relevant_dofs_);
      build_cell_mass_sparsity(derivative_dsp);
      for (const auto &rcr : rcr_pc_dof)
        if (locally_owned_dofs_.is_element(rcr.second))
          derivative_dsp.add(rcr.second, rcr.second);
      SparsityTools::distribute_sparsity_pattern(derivative_dsp,
                                                 locally_owned_dofs_,
                                                 mpi_communicator_,
                                                 locally_relevant_dofs_);
      derivative_jacobian_matrix_->reinit(locally_owned_dofs_,
                                          locally_owned_dofs_,
                                          derivative_dsp,
                                          mpi_communicator_);
    }
    linear_system_matrix.clear();
    linear_system_matrix_is_initialized_ = false;

    // Keep only the ordinary interior trace pattern, rather than another copy
    // of the full Jacobian pattern. Build independently of the selected mode so
    // switching flux -> state can reuse the same mesh/ownership snapshot.
    DynamicSparsityPattern trace_dsp(n_total_dofs,
                                     n_total_dofs,
                                     locally_relevant_dofs_);
    build_trace_continuity_sparsity(trace_dsp);
    SparsityTools::distribute_sparsity_pattern(trace_dsp,
                                               locally_owned_dofs_,
                                               mpi_communicator_,
                                               locally_relevant_dofs_);
    state_trace_continuity_matrix_.reinit(locally_owned_dofs_,
                                          locally_owned_dofs_,
                                          trace_dsp,
                                          mpi_communicator_);
    for (const auto &p : trace_continuity_pairs)
      {
        state_trace_continuity_matrix_.add(p.a_dup, p.a_dup, 1.);
        state_trace_continuity_matrix_.add(p.a_dup, p.a_canon, -1.);
        state_trace_continuity_matrix_.add(p.u_dup, p.u_dup, 1.);
        state_trace_continuity_matrix_.add(p.u_dup, p.u_canon, -1.);
      }
    state_trace_continuity_matrix_.compress(VectorOperation::add);
    build_invariant_state_jacobian_matrix();
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_vessel_tables()
  {
    const unsigned int n_vid =
      vessel_map.empty() ? 0 : vessel_map.rbegin()->first + 1;
    vessel_table_.assign(n_vid, nullptr);
    for (const auto &[vid, vessel] : vessel_map)
      vessel_table_[vid] = &vessel;
    arc_bounds_table_.assign(n_vid, {0.0, 0.0});
    has_arc_bounds_.assign(n_vid, false);
    for (const auto &[vid, bounds] : vessel_s_bounds)
      if (vid < n_vid)
        {
          arc_bounds_table_[vid] = bounds;
          has_arc_bounds_[vid]   = true;
        }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_boundary_face_table()
  {
    // Same precedence as the closures in assemble_trace_boundary_equations().
    boundary_face_table_.clear();
    boundary_face_table_.reserve(boundary_faces.size());
    for (const auto &face : boundary_faces)
      {
        BoundaryFaceInfo info;
        info.boundary_id = face.cell->face(face.face_no)->boundary_id();
        const auto bid   = info.boundary_id;

        const auto rcr = rcr_map.find(bid);
        if (rcr != rcr_map.end())
          info.rcr = &rcr->second;
        const auto port = terminal_ports.find(bid);
        if (port != terminal_ports.end())
          info.port = &port->second;
        const auto links = terminal_links.find(bid);
        info.linked      = links != terminal_links.end();
        if (info.linked)
          info.links = &links->second;
        const auto pc = rcr_pc_dof.find(bid);
        if (pc != rcr_pc_dof.end())
          info.pc_dof = pc->second;
        info.rcr_active = outlet_type == "RCR" && info.rcr != nullptr &&
                          (info.rcr->R1 > 0.0 || info.rcr->R2 > 0.0);

        if (outlet_type == "Dirichlet")
          info.closure = BoundaryClosure::dirichlet;
        else if (bid == 0)
          info.closure = BoundaryClosure::inflow;
        else if (sealed_terminal_ids.count(bid))
          info.closure = BoundaryClosure::sealed;
        else if (info.linked)
          info.closure = BoundaryClosure::linked;
        else if (info.rcr_active)
          info.closure = BoundaryClosure::rcr;
        else
          info.closure = BoundaryClosure::reflection;
        boundary_face_table_.push_back(info);
      }
  }

  template <int dim, int spacedim>
  bool
  BloodFlowSystem<dim, spacedim>::rhs_is_zero() const
  {
    std::istringstream components(rhs_function.get_expression());
    std::string        component;
    while (std::getline(components, component, ';'))
      {
        const auto first = component.find_first_not_of(" \t");
        if (first == std::string::npos)
          return false;
        const auto last    = component.find_last_not_of(" \t");
        component          = component.substr(first, last - first + 1);
        std::size_t parsed = 0;
        try
          {
            if (std::stod(component, &parsed) != 0.0 ||
                parsed != component.size())
              return false;
          }
        catch (const std::exception &)
          {
            return false;
          }
      }
    return true;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_assembly_tables()
  {
    static_assert(dim == 1, "The assembly tables assume 1-D cells.");
    // Same rule as the quadrature of the cell residual and Jacobian.
    const QGauss<dim> quadrature(std::max(fe_degree, 1u) + 1);
    cell_quadrature_points_.clear();
    cell_quadrature_weights_.clear();
    for (unsigned int q = 0; q < quadrature.size(); ++q)
      {
        cell_quadrature_points_.push_back(quadrature.point(q)[0]);
        cell_quadrature_weights_.push_back(quadrature.weight(q));
      }

    end_shape_values_.clear();
    for (unsigned int index = 0; index < fe_collection_.size(); ++index)
      {
        const auto    &fe = fe_collection_[index];
        EndShapeValues table;
        for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
          table.component.push_back(fe.system_to_component_index(i).first);
        const unsigned int n_q = cell_quadrature_points_.size();
        table.value.assign(fe.n_dofs_per_cell() * n_q, 0.0);
        table.derivative.assign(fe.n_dofs_per_cell() * n_q, 0.0);
        for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
          if (table.component[i] <= 1)
            for (unsigned int q = 0; q < n_q; ++q)
              {
                Point<dim> xi;
                xi[0]                    = cell_quadrature_points_[q];
                const unsigned int c     = table.component[i];
                table.value[i * n_q + q] = fe.shape_value_component(i, xi, c);
                table.derivative[i * n_q + q] =
                  fe.shape_grad_component(i, xi, c)[0];
              }
        for (unsigned int f = 0; f < 2; ++f)
          {
            Point<dim> end;
            end[0] = static_cast<double>(f);
            for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
              {
                const unsigned int c = table.component[i];
                if (c > 1)
                  continue;
                const double phi = fe.shape_value_component(i, end, c);
                if (phi != 0.0)
                  (c == 0 ? table.area : table.velocity)[f].emplace_back(i,
                                                                         phi);
              }
          }
        end_shape_values_.push_back(std::move(table));
      }

    const auto &fe = fe_collection_[0];
    for (unsigned int f = 0; f < 2; ++f)
      {
        trace_dof_on_face_[f] = {numbers::invalid_unsigned_int,
                                 numbers::invalid_unsigned_int};
        for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
          {
            const unsigned int c = fe.system_to_component_index(i).first;
            if ((c == 2 || c == 3) && fe.has_support_on_face(i, f))
              (c == 2 ? trace_dof_on_face_[f].first :
                        trace_dof_on_face_[f].second) = i;
          }
      }
  }

  // ============================================================================
  // setup_system
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::setup_system()
  {
    TimerOutput::Scope timer(computing_timer, "setup_system");

    build_global_vessel_data();
    dof_handler_.reinit(triangulation_);
    fe_collection_ = hp::FECollection<dim, spacedim>();
    fe_collection_.push_back(
      FESystem<dim, spacedim>(FE_DGQ<dim, spacedim>(fe_degree),
                              2,
                              FE_DGQ<dim, spacedim>(1),
                              2,
                              FE_Nothing<dim, spacedim>(),
                              1));
    fe_collection_.push_back(
      FESystem<dim, spacedim>(FE_DGQ<dim, spacedim>(fe_degree),
                              2,
                              FE_DGQ<dim, spacedim>(1),
                              2,
                              FE_DGQ<dim, spacedim>(0),
                              1));
    unsigned int invalid_terminal_cell = 0;
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          unsigned int capacitors = 0;
          if (outlet_type == "RCR")
            for (const auto f : cell->face_indices())
              if (cell->face(f)->at_boundary())
                {
                  const auto bid = cell->face(f)->boundary_id();
                  if (bid != 0 && rcr_map.count(bid) && rcr_map.at(bid).C > 0.)
                    ++capacitors;
                }
          invalid_terminal_cell |= capacitors > 1;
          cell->set_active_fe_index(capacitors > 0 ? 1 : 0);
        }
    AssertThrow(
      Utilities::MPI::max(invalid_terminal_cell, mpi_communicator_) == 0,
      ExcMessage(
        "A custom mesh with two capacitor terminals on one cell must be refined."));
    dof_handler_.distribute_dofs(fe_collection_);
    build_assembly_tables();

    if (outlet_type == "RCR")
      AssertThrow(!terminal_boundary_ids.empty(),
                  ExcMessage("No terminal boundaries found anywhere in the "
                             "network."));

    detect_junctions();
    build_rcr_dof_map();
    build_face_dof_map();
    setup_terminal_connections();
    build_boundary_face_table();

    // ---- index sets ---------------------------------------------------------
    locally_owned_dofs_ = dof_handler_.locally_owned_dofs();
    locally_relevant_dofs_ =
      DoFTools::extract_locally_relevant_dofs(dof_handler_);
    // Resistive links can join terminals on distant mesh partitions. Import
    // their endpoint pressures along with the ordinary geometric ghost layer.
    for (const auto &face : boundary_faces)
      {
        const auto bid = face.cell->face(face.face_no)->boundary_id();
        if (terminal_links.count(bid))
          for (const auto &[other, resistance] : terminal_links.at(bid))
            locally_relevant_dofs_.add_index(terminal_pressure_dof(other));
      }
    locally_relevant_dofs_.compress();

    // Component index sets: the differential rows of the DAE (cell A, U and the
    // capacitor pressures) versus the algebraic ones (the traces).  Taken from
    // a ComponentMask, so they are right with or without renumbering.
    {
      cell_dofs_owned = DoFTools::extract_dofs(
        dof_handler_, ComponentMask({true, true, false, false, false}));
      trace_dofs_owned = DoFTools::extract_dofs(
        dof_handler_, ComponentMask({false, false, true, true, false}));
      for (unsigned int c = 0; c < component_dofs_.size(); ++c)
        component_dofs_[c] =
          DoFTools::extract_dofs(dof_handler_,
                                 fe_collection_.component_mask(
                                   FEValuesExtractors::Scalar(c)));

      differential_dofs_.clear();
      differential_dofs_.set_size(n_total_dofs);
      differential_dofs_.add_indices(cell_dofs_owned);
      differential_dofs_.add_indices(rcr_dofs_owned);
      differential_dofs_.compress();

      algebraic_dofs_ = trace_dofs_owned;
    }

    // ---- sparsity + matrices ------------------------------------------------
    build_extended_sparsity_pattern();

    // ---- vectors ------------------------------------------------------------
    solution.reinit(locally_owned_dofs_, mpi_communicator_);
    solution_dot.reinit(locally_owned_dofs_, mpi_communicator_);
    pressure_.reinit(locally_owned_dofs_, mpi_communicator_);
    residual_F.reinit(locally_owned_dofs_, mpi_communicator_);

    y_relevant.reinit(locally_owned_dofs_,
                      locally_relevant_dofs_,
                      mpi_communicator_);
    if (verbosity > 0)
      pcout << "  cell DoFs (differential): "
            << Utilities::MPI::sum<types::global_dof_index>(
                 cell_dofs_owned.n_elements(), mpi_communicator_)
            << "\n  trace DoFs (algebraic)  : "
            << Utilities::MPI::sum<types::global_dof_index>(
                 trace_dofs_owned.n_elements(), mpi_communicator_)
            << "\n  total DoFs              : " << n_total_dofs << std::endl;
  }

  // ============================================================================
  // initialize_terminal_capacitors
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::initialize_terminal_capacitors()
  {
    terminal_Pc_storage.clear();

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;

        const unsigned int vid = cell->material_id();

        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            if (!cell->face(f)->at_boundary())
              continue;
            if (is_junction_face(cell->id(), f))
              continue;

            const types::boundary_id bid = cell->face(f)->boundary_id();
            if (bid != 0 && rcr_map.count(bid))
              terminal_Pc_storage.try_emplace(bid, vessel_map.at(vid).p_d);
          }
      }
  }

  // ============================================================================
  // compute_initial_solution
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::compute_initial_solution(VectorType  &dst,
                                                           const double t)
  {
    TimerOutput::Scope timer(computing_timer, "compute_initial_solution");
    if (initial_state_source == "steady network")
      {
        compute_steady_network_initial_solution(dst, t);
        return;
      }


    dst = 0.0;

    // ---- cell block and this cell's own trace pair --------------------------
    // Both are DoFs of a locally owned cell, hence owned here, so the whole
    // loop writes with insert semantics and no row is touched twice.
    std::vector<types::global_dof_index> ldofs(
      fe_collection_.max_dofs_per_cell());

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;

        ldofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs);

        // Nodal interpolation of a_d(x).  For a linearly tapered radius a_d is
        // quadratic in x, so for fe_degree >= 2 the vessel starts exactly at
        // rest (A = a_d, U = 0 gives p = p0 + p_d everywhere).
        for (unsigned int i = 0; i < cell->get_fe().n_dofs_per_cell(); ++i)
          {
            const unsigned int comp =
              cell->get_fe().system_to_component_index(i).first;
            dst(ldofs[i]) =
              (comp == 0) ? compute_a_d_at_point(cell, support_point(cell, i)) :
                            0.0;
          }

        // Trace: seed A_hat with the diastolic area at that face and U_hat with
        // zero, which gives a zero numerical area flux on every face type.
        // Seeding both sides of an interior face from the same rule also starts
        // the continuity residual at zero.
        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            const auto [a_here, u_here] = face_trace_dofs(ldofs, f);
            dst(a_here)                 = compute_a_d_at_face(cell, f);
            dst(u_here)                 = 0.0;
          }
      }

    // ---- capacitor component ------------------------------------------------
    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;

        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            if (!cell->face(f)->at_boundary())
              continue;
            if (is_junction_face(cell->id(), f))
              continue;

            const auto pit = rcr_pc_dof.find(cell->face(f)->boundary_id());
            if (pit == rcr_pc_dof.end())
              continue;

            dst(pit->second) = vessel_map.at(cell->material_id()).p_d;
          }
      }

    dst.compress(VectorOperation::insert);
  }

  // ============================================================================
  // initialize_trace_unknowns
  //
  // Newton on the algebraic rows only, with the cell and capacitor rows pinned
  // by an identity so the same distributed matrix and solver can be reused.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::initialize_trace_unknowns(VectorType  &sol,
                                                            const double t)
  {
    correct_initial_traces(sol, t);
  }

  // ============================================================================
  // Cell mass is a global sparse operator. Dense element matrices below are
  // scratch objects, discarded after each cell is inserted.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::build_per_cell_mass_inv()
  {
    // Retain the public entry point used after explicit geometry changes.
    TimerOutput::Scope timer(computing_timer, "build_per_cell_mass_inv");
    derivative_jacobian_is_current_ = false;
    initial_cell_mass_inverse_.reset();
    assemble_cell_mass_matrix(cell_mass_matrix_, false);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_cell_mass_matrix(MatrixType &matrix,
                                                            const bool  inverse)
  {
    DynamicSparsityPattern               dsp(n_total_dofs,
                               n_total_dofs,
                               locally_relevant_dofs_);
    std::vector<types::global_dof_index> indices(
      fe_collection_.max_dofs_per_cell());
    build_cell_mass_sparsity(dsp);
    SparsityTools::distribute_sparsity_pattern(dsp,
                                               locally_owned_dofs_,
                                               mpi_communicator_,
                                               locally_relevant_dofs_);
    matrix.reinit(locally_owned_dofs_,
                  locally_owned_dofs_,
                  dsp,
                  mpi_communicator_);
    const QGauss<dim>           quad(fe_degree + 1);
    hp::FEValues<dim, spacedim> hp_fev(fe_collection_,
                                       hp::QCollection<dim>(quad),
                                       update_values | update_JxW_values);
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto        &fe = cell->get_fe();
          const unsigned int n  = fe.n_dofs_per_cell();
          indices.resize(n);
          cell->get_dof_indices(indices);
          hp_fev.reinit(cell);
          const auto        &fev = hp_fev.get_present_fe_values();
          FullMatrix<double> local(n, n);
          for (unsigned int q = 0; q < quad.size(); ++q)
            for (unsigned int i = 0; i < n; ++i)
              if (const auto component = fe.system_to_component_index(i).first;
                  component < 2)
                for (unsigned int j = 0; j < n; ++j)
                  if (fe.system_to_component_index(j).first == component)
                    local(i, j) += fev.shape_value(i, q) *
                                   fev.shape_value(j, q) * fev.JxW(q);
          if (inverse)
            {
              // Complete the scratch matrix only for inversion. Non-cell
              // identity entries are never inserted in the global operator.
              for (unsigned int i = 0; i < n; ++i)
                if (fe.system_to_component_index(i).first >= 2)
                  local(i, i) = 1.;
              local.gauss_jordan();
            }
          for (unsigned int i = 0; i < n; ++i)
            if (const auto component = fe.system_to_component_index(i).first;
                component < 2)
              for (unsigned int j = 0; j < n; ++j)
                if (fe.system_to_component_index(j).first == component)
                  matrix.add(indices[i], indices[j], local(i, j));
        }
    matrix.compress(VectorOperation::add);
  }

  template <int dim, int spacedim>
  const MatrixType &
  BloodFlowSystem<dim, spacedim>::initial_cell_mass_inverse()
  {
    if (!initial_cell_mass_inverse_)
      {
        TimerOutput::Scope timer(computing_timer,
                                 "build_initial_cell_mass_inverse");
        auto               inverse = std::make_unique<MatrixType>();
        assemble_cell_mass_matrix(*inverse, true);
        initial_cell_mass_inverse_ = std::move(inverse);
      }
    return *initial_cell_mass_inverse_;
  }

  // ============================================================================
  // open_csv_files
  //
  // One CSV for the selected vessels' arc-length midpoints. The probe
  // cell is chosen by a global argmin over the distance to the midpoint: each
  // rank offers its best locally owned candidate and the rank holding the
  // overall winner evaluates the probe. Rank zero writes gathered snapshots
  // ordered by vessel ID, so neither records nor files are duplicated in MPI.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::open_csv_files()
  {
    // Every rank may open a vessel file, so every rank makes sure the
    // directory exists (create_directories is a no-op when it already does).
    if (!output_directory.empty())
      std::filesystem::create_directories(output_directory);

    collective_table_action(mpi_communicator_, [&]() { close_csv_files(); });
    mach_warning_active.clear();
    if (!write_solution_output)
      return;

    if (!output_terminal_csv_file.empty())
      {
        std::vector<unsigned int> local_terminal_ids;
        for (const auto &cell : dof_handler_.active_cell_iterators())
          if (cell->is_locally_owned())
            for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
              if (cell->face(f)->at_boundary() &&
                  !is_junction_face(cell->id(), f))
                local_terminal_ids.push_back(cell->face(f)->boundary_id());
        std::map<unsigned int, unsigned int> terminal_counts;
        for (const auto &ids :
             Utilities::MPI::all_gather(mpi_communicator_, local_terminal_ids))
          for (const auto id : ids)
            ++terminal_counts[id];
        for (const auto &entry : terminal_counts)
          AssertThrow(entry.second == 1,
                      ExcMessage(
                        "Terminal boundary ids must be globally unique"));
        std::string error;
        if (this_mpi_process == 0)
          try
            {
              const auto filename = std::filesystem::path(output_directory) /
                                    output_terminal_csv_file;
              if (filename.has_parent_path())
                std::filesystem::create_directories(filename.parent_path());
              csv_terminal.open(filename.string(),
                                {{"time_s", ColumnType::real},
                                 {"pressure_Pa", ColumnType::real},
                                 {"flow_m3_s", ColumnType::real},
                                 {"boundary_id", ColumnType::integer},
                                 {"vessel_id", ColumnType::integer},
                                 {"label", ColumnType::text}});
            }
          catch (const std::exception &exception)
            {
              error = exception.what();
            }
        error = Utilities::MPI::broadcast(mpi_communicator_, error, 0);
        AssertThrow(error.empty(), ExcMessage(error));
      }
    probe_targets.clear();

    collective_table_action(mpi_communicator_, [&]() {
      if (this_mpi_process == 0 && !output_network_terminals_csv_file.empty())
        {
          TableOutput terminals;
          terminals.open(prepare_table_path(output_directory,
                                            output_network_terminals_csv_file),
                         {{"boundary_id", ColumnType::integer},
                          {"vessel_id", ColumnType::integer},
                          {"label", ColumnType::text},
                          {"R1", ColumnType::real},
                          {"R2", ColumnType::real},
                          {"C", ColumnType::real},
                          {"P_out", ColumnType::real},
                          {"P_out_is_time_dependent", ColumnType::integer}});
          for (const auto &[vid, ids] : vessel_terminals)
            for (const auto id : ids)
              {
                const auto &rcr = rcr_map.at(id);
                write_table_row(terminals,
                                id,
                                vid,
                                rcr.label,
                                rcr.R1,
                                rcr.R2,
                                rcr.C,
                                rcr.P_out,
                                !rcr.outlet_pressure_series.empty());
              }
          terminals.close();
        }
    });

    if (output_vessel_csv_file.empty())
      return;
    std::set<unsigned int> selected;
    for (const auto value : vessel_probe_ids)
      {
        AssertThrow(vessel_map.count(value),
                    ExcMessage("Unknown vessel probe ID " +
                               std::to_string(value)));
        selected.insert(value);
      }
    collective_table_action(mpi_communicator_, [&]() {
      if (this_mpi_process == 0)
        {
          csv_vessel.open(prepare_table_path(output_directory,
                                             output_vessel_csv_file),
                          {{"time_s", ColumnType::real},
                           {"vessel_id", ColumnType::integer},
                           {"pressure_Pa", ColumnType::real},
                           {"flow_m3_s", ColumnType::real},
                           {"area_m2", ColumnType::real},
                           {"velocity_m_s", ColumnType::real}});
        }
    });

    // Fill vessel ids collected in the map to a vector for fast access
    std::vector<unsigned int> probe_vessels;
    for (const auto &[vid, vpp] : vessel_map)
      {
        (void)vpp;
        if (selected.empty() || selected.count(vid) > 0)
          probe_vessels.push_back(vid);
      }

    const unsigned int n_probes = probe_vessels.size();
    const unsigned int n_vessel_ids =
      vessel_map.empty() ? 0 : vessel_map.rbegin()->first + 1;
    std::vector<unsigned int> probe_slot(n_vessel_ids,
                                         numbers::invalid_unsigned_int);
    std::vector<double>       s_mid(n_probes, 0.0);
    for (unsigned int k = 0; k < n_probes; ++k)
      {
        probe_slot[probe_vessels[k]] = k;
        const auto it                = vessel_s_bounds.find(probe_vessels[k]);
        if (it != vessel_s_bounds.end())
          s_mid[k] = 0.5 * (it->second.first + it->second.second);
      }

    // Pick, per vessel, the cell whose arc-length interval contains s_mid
    // (distance 0) and probe it at the reference coordinate of s_mid.
    // Probing at the centre of the nearest cell instead would move the probe
    // with the mesh (L/2, L/4, 3L/8, ... for 1, 2, 4, ... cells per vessel),
    // and runs on different refinements would not be comparable. One pass
    // over the owned cells updates the candidate of the cell's vessel; the
    // first cell with the smallest distance wins.
    std::vector<double> best_dist(n_probes, std::numeric_limits<double>::max());
    std::vector<double> best_xi(n_probes, 0.5);
    std::vector<typename DoFHandler<dim, spacedim>::active_cell_iterator>
                      best_cell(n_probes);
    std::vector<bool> found(n_probes, false);

    if (dof_handler_.get_triangulation().n_active_cells() > 0)
      for (const auto &cell : dof_handler_.active_cell_iterators())
        {
          if (!cell->is_locally_owned())
            continue;
          const unsigned int vid = cell->material_id();
          if (vid >= n_vessel_ids ||
              probe_slot[vid] == numbers::invalid_unsigned_int)
            continue;
          const unsigned int k = probe_slot[vid];

          const Tensor<1, spacedim> d_hat = compute_directional_vector(cell);
          const double              s0    = cell->vertex(0) * d_hat;
          const double              s1    = cell->vertex(1) * d_hat;
          const double              d =
            std::max(0.0, std::max(s0 - s_mid[k], s_mid[k] - s1));
          if (d < best_dist[k])
            {
              best_dist[k] = d;
              best_cell[k] = cell;
              best_xi[k]   = std::clamp((s_mid[k] - s0) / (s1 - s0), 0.0, 1.0);
              found[k]     = true;
            }
        }

    // Two reductions for all vessels together. Ties are broken by rank, so
    // exactly one rank claims each vessel even if two of them report the same
    // distance.
    std::vector<double> global_dist(n_probes);
    Utilities::MPI::min(ArrayView<const double>(best_dist),
                        mpi_communicator_,
                        make_array_view(global_dist));
    std::vector<unsigned int> candidate(n_probes);
    for (unsigned int k = 0; k < n_probes; ++k)
      candidate[k] = found[k] && best_dist[k] <= global_dist[k] ?
                       this_mpi_process :
                       numbers::invalid_unsigned_int;
    std::vector<unsigned int> winning_rank(n_probes);
    Utilities::MPI::min(ArrayView<const unsigned int>(candidate),
                        mpi_communicator_,
                        make_array_view(winning_rank));

    for (unsigned int k = 0; k < n_probes; ++k)
      if (found[k] && winning_rank[k] == this_mpi_process)
        probe_targets.emplace_back(probe_vessels[k], best_cell[k], best_xi[k]);
  }

  // ============================================================================
  // write_csv_row
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::write_csv_row(const double      t,
                                                const VectorType &sol,
                                                const VectorType *ydot)
  {
    (void)ydot;
    if (!output_terminal_csv_file.empty())
      {
        using Row = std::pair<unsigned int, std::vector<std::string>>;
        std::vector<Row> local_rows;
        std::string      error;
        try
          {
            for (const auto &cell : dof_handler_.active_cell_iterators())
              if (cell->is_locally_owned())
                for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell;
                     ++f)
                  if (cell->face(f)->at_boundary() &&
                      !is_junction_face(cell->id(), f))
                    {
                      const auto bid  = cell->face(f)->boundary_id();
                      double     area = 0., velocity = 0.;
                      get_face_trace(sol, cell, f, area, velocity);
                      (void)velocity;
                      const double pressure =
                        compute_physical_pressure(area,
                                                  cell->material_id(),
                                                  compute_a_d_at_face(cell, f),
                                                  t,
                                                  cell->face(f)->center(),
                                                  cell->id());
                      const auto        rcr = rcr_map.find(bid);
                      const std::string label =
                        sealed_terminal_ids.count(bid) ?
                          "sealed" :
                        rcr == rcr_map.end() ?
                          "boundary_" + std::to_string(bid) :
                          rcr->second.label;
                      local_rows.emplace_back(
                        bid,
                        std::vector<std::string>{
                          csv_cell(t),
                          csv_cell(pressure),
                          csv_cell(numerical_area_flux(cell, f, sol)),
                          csv_cell(bid),
                          csv_cell(cell->material_id()),
                          label});
                    }
          }
        catch (const std::exception &exception)
          {
            error = exception.what();
          }
        for (const auto &message :
             Utilities::MPI::all_gather(mpi_communicator_, error))
          AssertThrow(message.empty(), ExcMessage(message));
        auto parts = Utilities::MPI::gather(mpi_communicator_, local_rows, 0);
        if (this_mpi_process == 0)
          try
            {
              std::vector<Row> rows;
              for (auto &part : parts)
                for (auto &row : part)
                  rows.push_back(std::move(row));
              std::sort(rows.begin(),
                        rows.end(),
                        [](const Row &left, const Row &right) {
                          return left.first < right.first;
                        });
              // Buffer one snapshot, preserving CSV quoting/precision while
              // avoiding a filesystem flush for each individual terminal.
              if (csv_terminal.is_hdf5())
                for (const auto &row : rows)
                  csv_terminal.write(row.second);
              else
                {
                  std::ostringstream snapshot;
                  for (const auto &row : rows)
                    csv_write_record(snapshot, row.second);
                  csv_terminal.csv_stream() << snapshot.str();
                }
              csv_terminal.flush();
            }
          catch (const std::exception &exception)
            {
              error = exception.what();
            }
        error = Utilities::MPI::broadcast(mpi_communicator_, error, 0);
        AssertThrow(error.empty(), ExcMessage(error));
      }
    if (output_vessel_csv_file.empty())
      return;
    using ProbeRow = std::pair<unsigned int, std::vector<std::string>>;
    std::vector<ProbeRow> local_probe_rows;
    collective_table_action(mpi_communicator_, [&]() {
      for (const auto &[vid, cell, xi] : probe_targets)
        {
          const Point<dim> xi_probe =
            (dim == 1) ? Point<dim>(xi) : Point<dim>();

          // The probe cell is locally owned, so every one of its DoFs is owned
          // here and can be read straight out of the non-ghosted vector.
          std::vector<types::global_dof_index> ldofs;
          ldofs.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(ldofs);

          double A_val = 0.0, U_val = 0.0;
          for (unsigned int i = 0; i < ldofs.size(); ++i)
            {
              const double       phi = cell->get_fe().shape_value(i, xi_probe);
              const unsigned int comp =
                cell->get_fe().system_to_component_index(i).first;
              if (comp == 0)
                A_val += sol(ldofs[i]) * phi;
              else if (comp == 1)
                U_val += sol(ldofs[i]) * phi;
            }

          const Point<spacedim> x_probe =
            cell->vertex(0) + xi * (cell->vertex(1) - cell->vertex(0));
          const double P_Pa =
            compute_physical_pressure(A_val,
                                      vid,
                                      compute_a_d_at_point(cell, x_probe),
                                      t,
                                      x_probe,
                                      cell->id());
          local_probe_rows.emplace_back(
            vid,
            std::vector<std::string>{csv_cell(t),
                                     csv_cell(vid),
                                     csv_cell(P_Pa),
                                     csv_cell(A_val * U_val),
                                     csv_cell(A_val),
                                     csv_cell(U_val)});
        }
    });
    const auto parts =
      Utilities::MPI::gather(mpi_communicator_, local_probe_rows, 0);
    collective_table_action(mpi_communicator_, [&]() {
      if (this_mpi_process == 0 && csv_vessel.is_open())
        {
          std::vector<ProbeRow> rows;
          for (const auto &part : parts)
            rows.insert(rows.end(), part.begin(), part.end());
          std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
          });
          for (const auto &row : rows)
            csv_vessel.write(row.second);
          csv_vessel.flush();
        }
    });
  }

  // ============================================================================
  // close_csv_files
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::close_csv_files()
  {
    flow_regime_log.close();
    if (csv_vessel.is_open())
      csv_vessel.close();
    if (csv_terminal.is_open())
      csv_terminal.close();
  }

  // ============================================================================
  // HLL flux (residual)
  // ============================================================================
  template <int dim, int spacedim>
  std::array<double, 2>
  BloodFlowSystem<dim, spacedim>::hll_flux(
    const double       bn_L,
    const double       bn_R,
    const double       A_L,
    const double       U_L,
    const double       A_R,
    const double       U_R,
    const unsigned int vid_L,
    const unsigned int vid_R,
    const double       ad_L,
    const double       ad_R,
    const double       external_pressure_L,
    const double       external_pressure_R) const
  {
    const double c_L = compute_wave_speed(A_L, vid_L, ad_L);
    const double c_R = compute_wave_speed(A_R, vid_R, ad_R);
    // States retain their vessel-tangent velocity on either half-face.
    const double U_bar = 0.5 * (bn_L * U_L + bn_R * U_R);
    const double c_bar = 0.5 * (c_L + c_R);
    const double s_L   = U_bar - c_bar;
    const double s_R   = U_bar + c_bar;
    const double FAL   = scalar_area_flux(bn_L, A_L, U_L);
    const double FUL =
      scalar_momentum_flux(bn_L,
                           U_L,
                           compute_pressure_value(A_L, vid_L, ad_L) +
                             external_pressure_L,
                           density);
    const double FAR = scalar_area_flux(bn_R, A_R, U_R);
    const double FUR =
      scalar_momentum_flux(bn_R,
                           U_R,
                           compute_pressure_value(A_R, vid_R, ad_R) +
                             external_pressure_R,
                           density);

    if (s_L >= 0.0)
      return {{FAL, FUL}};
    if (s_R <= 0.0)
      return {{FAR, FUR}};

    const double inv = 1.0 / (s_R - s_L);
    return {{(s_R * FAL - s_L * FAR + s_R * s_L * (A_R - A_L)) * inv,
             (s_R * FUL - s_L * FUR + s_R * s_L * (U_R - U_L)) * inv}};
  }

  // ============================================================================
  // HLL flux Jacobian (linearised w.r.t. trial perturbations dA_L,
  // dU_L, …)
  // ============================================================================
  template <int dim, int spacedim>
  std::array<double, 2>
  BloodFlowSystem<dim, spacedim>::hll_flux_jac(const double       bn_L,
                                               const double       bn_R,
                                               const double       A_L,
                                               const double       U_L,
                                               const double       A_R,
                                               const double       U_R,
                                               const double       dA_L,
                                               const double       dU_L,
                                               const double       dA_R,
                                               const double       dU_R,
                                               const unsigned int vid_L,
                                               const unsigned int vid_R,
                                               const double       ad_L,
                                               const double       ad_R) const
  {
    const double c_L         = compute_wave_speed(A_L, vid_L, ad_L);
    const double c_R         = compute_wave_speed(A_R, vid_R, ad_R);
    const double U_bar       = 0.5 * (bn_L * U_L + bn_R * U_R);
    const double c_bar       = 0.5 * (c_L + c_R);
    const double s_L         = U_bar - c_bar;
    const double s_R         = U_bar + c_bar;
    const double c2L_over_AL = c_L * c_L / A_L;
    const double c2R_over_AR = c_R * c_R / A_R;

    const double FAL_j = scalar_area_flux_jac(bn_L, A_L, U_L, dA_L, dU_L);
    const double FUL_j =
      scalar_momentum_flux_jac(bn_L, c2L_over_AL, U_L, dA_L, dU_L);
    const double FAR_j = scalar_area_flux_jac(bn_R, A_R, U_R, dA_R, dU_R);
    const double FUR_j =
      scalar_momentum_flux_jac(bn_R, c2R_over_AR, U_R, dA_R, dU_R);

    if (s_L >= 0.0)
      return {{FAL_j, FUL_j}};
    if (s_R <= 0.0)
      return {{FAR_j, FUR_j}};

    const double          inv    = 1.0 / (s_R - s_L);
    std::array<double, 2> result = {
      {(s_R * FAL_j - s_L * FAR_j + s_R * s_L * (dA_R - dA_L)) * inv,
       (s_R * FUL_j - s_L * FUR_j + s_R * s_L * (dU_R - dU_L)) * inv}};
    // The HLL wave speeds depend on state for every wall law.
    {
      const double du = .5 * (bn_L * dU_L + bn_R * dU_R);
      const double dc =
        .5 * (compute_wave_speed_derivative(A_L, vid_L, ad_L) * dA_L +
              compute_wave_speed_derivative(A_R, vid_R, ad_R) * dA_R);
      const double dsL = du - dc, dsR = du + dc;
      const auto   flux = hll_flux(
        bn_L, bn_R, A_L, U_L, A_R, U_R, vid_L, vid_R, ad_L, ad_R, 0., 0.);
      const std::array<double, 2> left = {
        {scalar_area_flux(bn_L, A_L, U_L),
         scalar_momentum_flux(
           bn_L, U_L, compute_pressure_value(A_L, vid_L, ad_L), density)}};
      const std::array<double, 2> right = {
        {scalar_area_flux(bn_R, A_R, U_R),
         scalar_momentum_flux(
           bn_R, U_R, compute_pressure_value(A_R, vid_R, ad_R), density)}};
      const std::array<double, 2> jump = {{A_R - A_L, U_R - U_L}};
      for (unsigned int i = 0; i < 2; ++i)
        result[i] +=
          inv * (dsR * left[i] - dsL * right[i] +
                 (dsR * s_L + s_R * dsL) * jump[i] - (dsR - dsL) * flux[i]);
    }
    return result;
  }

  // HLL-HDG flux based on Paper "Hybridisable discontinuous
  // Galerkin formulation of compressible flows "

  template <int dim, int spacedim>
  std::array<double, 2>
  BloodFlowSystem<dim, spacedim>::hll_hdg_flux(
    const double bn_L,
    const double /*bn_R*/,
    const double A_L,
    const double U_L, // interior U_e
    const double A_R,
    const double U_R, // trace U_b
    const unsigned int /*vid_L*/,
    const unsigned int vid_R,
    const double /*ad_L*/,
    const double ad_R,
    const double /*external_pressure_L*/,
    const double external_pressure_R) const
  {
    // Stabilization from TRACE state only (eq. 37 of Vila-Perez et
    // al.)
    const double c_b    = compute_wave_speed(A_R, vid_R, ad_R);
    const double s_plus = std::max(0.0, U_R * bn_L + c_b); // s⁺ at trace

    // Physical flux at TRACE (F(U_b)·n)
    const double FA_b = scalar_area_flux(bn_L, A_R, U_R);
    const double FU_b =
      scalar_momentum_flux(bn_L,
                           U_R,
                           compute_pressure_value(A_R, vid_R, ad_R) +
                             external_pressure_R,
                           density);

    // Stabilization term: s⁺(U_e - U_b)
    const double FA = FA_b + s_plus * (A_L - A_R);
    const double FU = FU_b + s_plus * (U_L - U_R);

    return {{FA, FU}};
  }

  template <int dim, int spacedim>
  std::array<double, 2>
  BloodFlowSystem<dim, spacedim>::hll_hdg_flux_jac(
    const double bn_L,
    const double /*bn_R*/,
    const double A_L,
    const double U_L,
    const double A_R,
    const double U_R,
    const double dA_L,
    const double dU_L, // perturbation direction
    const double dA_R,
    const double dU_R,
    const unsigned int /*vid_L*/,
    const unsigned int vid_R,
    const double /*ad_L*/,
    const double ad_R) const
  {
    const double c_b    = compute_wave_speed(A_R, vid_R, ad_R);
    const double dc_b   = compute_wave_speed_derivative(A_R, vid_R, ad_R);
    const double s_plus = std::max(0.0, U_R * bn_L + c_b);

    // dF(U_b)·n / dU_b  (trace perturbation dA_R, dU_R)
    const double c2_over_A_b = c_b * c_b / A_R;
    const double dFA_b       = scalar_area_flux_jac(bn_L, A_R, U_R, dA_R, dU_R);
    const double dFU_b =
      scalar_momentum_flux_jac(bn_L, c2_over_A_b, U_R, dA_R, dU_R);

    if (s_plus <= 0.0)
      {
        // Pure upwind from trace — only trace terms survive
        return {{dFA_b, dFU_b}};
      }

    // d(s⁺)/d(A_R) = dc_b/dA_R * dA_R (if U_R*bn + c_b > 0)
    const double ds_plus_dAR = dc_b * dA_R;
    const double ds_plus_dUR = bn_L * dU_R;
    const double ds_plus     = ds_plus_dAR + ds_plus_dUR;

    const double dFA = dFA_b                     // dF(U_b)/d(U_b) * dU_b
                       + ds_plus * (A_L - A_R)   // d(s⁺)/d(U_b) * (U_e - U_b)
                       + s_plus * (dA_L - dA_R); // s⁺ * d(U_e - U_b)
    const double dFU = dFU_b + ds_plus * (U_L - U_R) + s_plus * (dU_L - dU_R);

    return {{dFA, dFU}};
  }

  // ============================================================================
  // Lax–Friedrichs flux (residual)
  // ============================================================================
  template <int dim, int spacedim>
  std::array<double, 2>
  BloodFlowSystem<dim, spacedim>::lf_flux(
    const double       bn_L,
    const double       bn_R,
    const double       A_L,
    const double       U_L,
    const double       A_R,
    const double       U_R,
    const unsigned int vid_L,
    const unsigned int vid_R,
    const double       ad_L,
    const double       ad_R,
    const double       external_pressure_L,
    const double       external_pressure_R) const
  {
    const double FAL = scalar_area_flux(bn_L, A_L, U_L);
    const double FUL =
      scalar_momentum_flux(bn_L,
                           U_L,
                           compute_pressure_value(A_L, vid_L, ad_L) +
                             external_pressure_L,
                           density);
    const double FAR = scalar_area_flux(bn_R, A_R, U_R);
    const double FUR =
      scalar_momentum_flux(bn_R,
                           U_R,
                           compute_pressure_value(A_R, vid_R, ad_R) +
                             external_pressure_R,
                           density);
    const double alpha =
      theta * compute_LF_penalty(
                A_L, A_R, U_L, U_R, bn_L, bn_R, vid_L, vid_R, ad_L, ad_R);

    return {{0.5 * (FAL + FAR) - 0.5 * alpha * (A_R - A_L),
             0.5 * (FUL + FUR) - 0.5 * alpha * (U_R - U_L)}};
  }

  template <int dim, int spacedim>
  std::array<double, 2>
  BloodFlowSystem<dim, spacedim>::numerical_external_pressure_flux(
    const double       bn_L,
    const double       bn_R,
    const double       A_L,
    const double       U_L,
    const double       A_R,
    const double       U_R,
    const unsigned int vid_L,
    const unsigned int vid_R,
    const double       a_d_L,
    const double       a_d_R,
    const double       external_pressure_L,
    const double       external_pressure_R) const
  {
    const double pressure_flux_L = external_pressure_L / density * bn_L;
    const double pressure_flux_R = external_pressure_R / density * bn_R;

    if (numerical_flux_type == NumericalFluxType::HLL_HDG)
      {
        // HLL-HDG evaluates the physical momentum flux at the trace state;
        // the stabilization is independent of prescribed pressure.
        return {{0.0, pressure_flux_R}};
      }

    if (numerical_flux_type == NumericalFluxType::HLL)
      {
        const double c_L   = compute_wave_speed(A_L, vid_L, a_d_L);
        const double c_R   = compute_wave_speed(A_R, vid_R, a_d_R);
        const double U_bar = 0.5 * (bn_L * U_L + bn_R * U_R);
        const double c_bar = 0.5 * (c_L + c_R);
        const double s_L   = U_bar - c_bar;
        const double s_R   = U_bar + c_bar;

        if (s_L >= 0.0)
          return {{0.0, pressure_flux_L}};
        if (s_R <= 0.0)
          return {{0.0, pressure_flux_R}};

        const double inv = 1.0 / (s_R - s_L);
        return {{0.0, (s_R * pressure_flux_L - s_L * pressure_flux_R) * inv}};
      }

    // Lax--Friedrichs stabilization acts only on the state jump and therefore
    // has no prescribed-pressure contribution.
    return {{0.0, 0.5 * (pressure_flux_L + pressure_flux_R)}};
  }

  // ============================================================================
  // Lax–Friedrichs flux Jacobian
  // ============================================================================
  template <int dim, int spacedim>
  std::array<double, 2>
  BloodFlowSystem<dim, spacedim>::lf_flux_jac(const double       bn_L,
                                              const double       bn_R,
                                              const double       A_L,
                                              const double       U_L,
                                              const double       A_R,
                                              const double       U_R,
                                              const double       dA_L,
                                              const double       dU_L,
                                              const double       dA_R,
                                              const double       dU_R,
                                              const unsigned int vid_L,
                                              const unsigned int vid_R,
                                              const double       ad_L,
                                              const double       ad_R) const
  {
    const double c2L = compute_wave_speed(A_L, vid_L, ad_L);
    const double c2R = compute_wave_speed(A_R, vid_R, ad_R);

    const double FAL_j = scalar_area_flux_jac(bn_L, A_L, U_L, dA_L, dU_L);
    const double FUL_j =
      scalar_momentum_flux_jac(bn_L, c2L * c2L / A_L, U_L, dA_L, dU_L);
    const double FAR_j = scalar_area_flux_jac(bn_R, A_R, U_R, dA_R, dU_R);
    const double FUR_j =
      scalar_momentum_flux_jac(bn_R, c2R * c2R / A_R, U_R, dA_R, dU_R);
    const double alpha =
      theta * compute_LF_penalty(
                A_L, A_R, U_L, U_R, bn_L, bn_R, vid_L, vid_R, ad_L, ad_R);

    std::array<double, 2> result = {
      {0.5 * (FAL_j + FAR_j) - 0.5 * alpha * (dA_R - dA_L),
       0.5 * (FUL_j + FUR_j) - 0.5 * alpha * (dU_R - dU_L)}};
    // State transmission retains the legacy frozen square-root penalty.
    // Flux transmission differentiates its active stabilization speed.
    if (interior_transmission == InteriorTransmission::flux)
      {
        const double dcL =
          compute_wave_speed_derivative(A_L, vid_L, ad_L) * dA_L;
        const double dcR =
          compute_wave_speed_derivative(A_R, vid_R, ad_R) * dA_R;
        const std::array<double, 4> waves = {{(U_L - c2L) * bn_L,
                                              (U_L + c2L) * bn_L,
                                              (U_R - c2R) * bn_R,
                                              (U_R + c2R) * bn_R}};
        const std::array<double, 4> dw    = {{(dU_L - dcL) * bn_L,
                                              (dU_L + dcL) * bn_L,
                                              (dU_R - dcR) * bn_R,
                                              (dU_R + dcR) * bn_R}};
        unsigned int                k     = 0;
        for (unsigned int i = 1; i < 4; ++i)
          if (std::abs(waves[i]) > std::abs(waves[k]))
            k = i;
        const double da = theta * (waves[k] >= 0. ? 1. : -1.) * dw[k];
        result[0] -= .5 * da * (A_R - A_L);
        result[1] -= .5 * da * (U_R - U_L);
      }
    return result;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_cell_residuals(
    const double t,
    const VectorType & /*y*/,
    VectorType                     &F,
    const ExternalPressureProvider *provider,
    const bool                      pressure_only)
  {
    TimerOutput::Scope timer(computing_timer, "assemble_cell_residuals");

    // 1-D cells are straight segments: x(xi) = v0 + xi (v1 - v0), JxW =
    // w_q |v1 - v0|, b . grad(phi) = (d phi / d xi) / |v1 - v0|, and b . n =
    // -1 at face 0 and +1 at face 1. Shape data come from the reference
    // tables built in build_assembly_tables().
    const unsigned int n_q      = cell_quadrature_points_.size();
    const bool         zero_rhs = rhs_is_zero();
    const bool         own_pressure_field =
      static_cast<bool>(external_pressure_provider);
    const bool any_pressure_field = provider != nullptr || own_pressure_field;
    if (!zero_rhs)
      rhs_function.set_time(t);

    const unsigned int  max_dofs = fe_collection_.max_dofs_per_cell();
    std::vector<double> local_values(max_dofs);
    std::vector<double> cell_rhs(max_dofs);
    std::vector<types::global_dof_index> ldofs(max_dofs);

    const double rho = density;

    const GhostedReadAccess<VectorType> y_values(y_relevant);
    OwnedWriteAccess<VectorType>        F_values(F);

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;
        const unsigned int n_dofs = cell->get_fe().n_dofs_per_cell();
        const auto        &table  = end_shape_values_[cell->active_fe_index()];

        ldofs.resize(n_dofs);
        cell->get_dof_indices(ldofs);
        local_values.resize(n_dofs);
        for (unsigned int i = 0; i < n_dofs; ++i)
          local_values[i] = y_values(ldofs[i]);
        cell_rhs.assign(n_dofs, 0.0);

        const unsigned int vid = cell->material_id();
        const double       eta = 2.0 * (friction_profile + 2.0) * numbers::PI *
                           vessel_data(vid).dynamic_viscosity / rho;
        const Point<spacedim>     v0    = cell->vertex(0);
        const Tensor<1, spacedim> edge  = cell->vertex(1) - v0;
        const double              h     = cell->vertex(1).distance(v0);
        const double              inv_h = 1.0 / h;

        // ---- Volume integral
        for (unsigned int q = 0; q < n_q; ++q)
          {
            const Point<spacedim> x   = v0 + cell_quadrature_points_[q] * edge;
            double                A_q = 0.0, U_q = 0.0;
            for (unsigned int i = 0; i < n_dofs; ++i)
              if (table.component[i] == 0)
                A_q += local_values[i] * table.value[i * n_q + q];
              else if (table.component[i] == 1)
                U_q += local_values[i] * table.value[i * n_q + q];

            const double A = std::max(A_q, minimum_positive_area_);
            const double U = U_q;
            double       P;
            if (pressure_only)
              P = any_pressure_field ?
                    external_pressure({t, x, vid, cell->id()}, provider) :
                    0.0;
            else
              {
                P =
                  compute_pressure_value(A, vid, compute_a_d_at_point(cell, x));
                if (own_pressure_field)
                  P += external_pressure({t, x, vid, cell->id()});
              }

            const double rhs_A = zero_rhs ? 0.0 : rhs_function.value(x, 0);
            const double rhs_U = zero_rhs ? 0.0 : rhs_function.value(x, 1);
            const double JxW   = cell_quadrature_weights_[q] * h;

            for (unsigned int i = 0; i < n_dofs; ++i)
              {
                const unsigned int comp = table.component[i];
                const double       phi  = table.value[i * n_q + q];
                const double b_grad_phi = table.derivative[i * n_q + q] * inv_h;

                if (comp == 0 && !pressure_only)
                  cell_rhs[i] += (rhs_A * phi + A * U * b_grad_phi) * JxW;
                else if (comp == 1)
                  {
                    if (pressure_only)
                      cell_rhs[i] += (P / rho) * b_grad_phi * JxW;
                    else
                      cell_rhs[i] +=
                        (rhs_U * phi + (0.5 * U * U + P / rho) * b_grad_phi -
                         eta * U / A * phi) *
                        JxW;
                  }
              }
          }

        // ---- Face flux: interior cell value vs. this cell's face trace.
        // Interior and trace state sit at the same point, so both pressures
        // use the a_d of the face.
        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            const auto [A_end, U_end] =
              cell_end_values(cell, f, local_values.data());
            const double A_in = std::max(A_end, minimum_positive_area_);
            const double U_in = U_end;
            const double A_hat =
              std::max(local_values[trace_dof_on_face_[f].first],
                       minimum_positive_area_);
            const double U_hat   = local_values[trace_dof_on_face_[f].second];
            const double ad_face = compute_a_d_at_face(cell, f);
            const double bn      = f == 1 ? 1.0 : -1.0;
            const double external_p =
              any_pressure_field ?
                external_pressure({t, cell->vertex(f), vid, cell->id()},
                                  provider) :
                0.0;

            const auto [FA, FU] =
              pressure_only ? numerical_external_pressure_flux(bn,
                                                               bn,
                                                               A_in,
                                                               U_in,
                                                               A_hat,
                                                               U_hat,
                                                               vid,
                                                               vid,
                                                               ad_face,
                                                               ad_face,
                                                               external_p,
                                                               external_p) :
                              numerical_flux(bn,
                                             bn,
                                             A_in,
                                             U_in,
                                             A_hat,
                                             U_hat,
                                             vid,
                                             vid,
                                             ad_face,
                                             ad_face,
                                             external_p,
                                             external_p);

            for (const auto &[i, phi] : table.area[f])
              cell_rhs[i] -= FA * phi;
            for (const auto &[i, phi] : table.velocity[f])
              cell_rhs[i] -= FU * phi;
          }

        // Every DoF of this FESystem is discontinuous, so all of `ldofs`
        // belongs to this cell alone and is owned by this rank.
        for (unsigned int i = 0; i < n_dofs; ++i)
          F_values.add(ldofs[i], cell_rhs[i]);
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_trace_interior_equations(
    const double                    t,
    const VectorType               &y,
    VectorType                     &F,
    const ExternalPressureProvider *provider,
    const bool                      pressure_only)
  {
    TimerOutput::Scope timer(computing_timer,
                             "assemble_trace_interior_equations");


    if (interior_transmission == InteriorTransmission::flux)
      {
        const FEValuesExtractors::Scalar area(0), velocity(1);
        const QGauss<dim - 1>            quadrature(1);
        hp::FEFaceValues<dim, spacedim>  values(
          fe_collection_,
          hp::QCollection<dim - 1>(quadrature),
          update_values | update_normal_vectors | update_quadrature_points);
        for (const auto &face : interior_faces)
          for (unsigned int side = 0; side < 2; ++side)
            {
              const auto &cell = side == 0 ? face.cell : face.neighbor;
              const auto  f = side == 0 ? face.face_no : face.neighbor_face_no;
              const auto &trace =
                side == 0 ? face.cell_trace : face.neighbor_trace;
              values.reinit(cell, f);
              const auto         &fev = values.get_present_fe_values();
              std::vector<double> a(1), u(1);
              fev[area].get_function_values(y, a);
              fev[velocity].get_function_values(y, u);
              const double bn =
                compute_tangent_normal_product(cell, fev.normal_vector(0));
              const double ad       = compute_a_d_at_face(cell, f);
              const double pressure = external_pressure(
                {t, fev.quadrature_point(0), cell->material_id(), cell->id()},
                provider);
              // These are the same side traces and pressure arguments used by
              // the cell's face term, including at a pressure discontinuity.
              const auto flux =
                pressure_only ?
                  numerical_external_pressure_flux(
                    bn,
                    bn,
                    std::max(a[0], minimum_positive_area_),
                    u[0],
                    std::max(static_cast<double>(y[trace.a_hat_dof]),
                             minimum_positive_area_),
                    y[trace.u_hat_dof],
                    cell->material_id(),
                    cell->material_id(),
                    ad,
                    ad,
                    pressure,
                    pressure) :
                  numerical_flux(bn,
                                 bn,
                                 std::max(a[0], minimum_positive_area_),
                                 u[0],
                                 std::max(static_cast<double>(
                                            y[trace.a_hat_dof]),
                                          minimum_positive_area_),
                                 y[trace.u_hat_dof],
                                 cell->material_id(),
                                 cell->material_id(),
                                 ad,
                                 ad,
                                 pressure,
                                 pressure);
              F(face.trace.a_hat_dof) += flux[0];
              F(face.trace.u_hat_dof) += flux[1];
            }
        return;
      }

    // FEValues and FEFaceValues read through the ghosted state vector. It
    // is sized dof_handler_.n_dofs(), which get_function_values() asserts, and
    // it holds every entry a locally owned cell can ask for, including the ones
    // on its ghost neighbours.
    const VectorType &y_cell = y_relevant;

    const FEValuesExtractors::Scalar area_extractor(0);
    const FEValuesExtractors::Scalar velocity_extractor(1);
    // const FEValuesExtractors::Scalar a_hat_extractor(2); // trace area
    // const FEValuesExtractors::Scalar u_hat_extractor(3); // trace velocity

    const QGauss<dim - 1> quad_face(1); // each 1-D face is a single 0-D point
    hp::FEFaceValues<dim, spacedim> hp_fef(fe_collection_,
                                           hp::QCollection<dim - 1>(quad_face),
                                           update_values |
                                             update_normal_vectors |
                                             update_quadrature_points);

    for (const auto &face : interior_faces)
      {
        const auto        &cell  = face.cell;
        const auto        &nb    = face.neighbor;
        const unsigned int f     = face.face_no;
        const unsigned int nb_f  = face.neighbor_face_no;
        const unsigned int vid_L = cell->material_id();
        const unsigned int vid_R = nb->material_id();
        // A non-junction interior face joins two cells of the same vessel
        // at one point, so both states and the trace share its a_d.
        const double ad_face = compute_a_d_at_face(cell, f);
        const double ad_L    = ad_face;
        const double ad_R    = ad_face;
        // Interior cell values at face — use y_cell, not y
        hp_fef.reinit(cell, f);
        const double bn_L = compute_interior_tangent_normal_product(
          cell, hp_fef.get_present_fe_values().get_normal_vectors()[0]);

        std::vector<double> A_L_v(1), U_L_v(1);
        hp_fef.get_present_fe_values()[area_extractor].get_function_values(
          y_cell, A_L_v);
        hp_fef.get_present_fe_values()[velocity_extractor].get_function_values(
          y_cell, U_L_v);

        hp_fef.reinit(nb, nb_f);
        const double bn_R = compute_interior_tangent_normal_product(
          nb, hp_fef.get_present_fe_values().get_normal_vectors()[0]);

        std::vector<double> A_R_v(1), U_R_v(1);
        hp_fef.get_present_fe_values()[area_extractor].get_function_values(
          y_cell, A_R_v);
        hp_fef.get_present_fe_values()[velocity_extractor].get_function_values(
          y_cell, U_R_v);

        const double           A_L = std::max(A_L_v[0], minimum_positive_area_);
        const double           U_L = U_L_v[0];
        const double           A_R = std::max(A_R_v[0], minimum_positive_area_);
        const double           U_R = U_R_v[0];
        const Point<spacedim> &point =
          hp_fef.get_present_fe_values().get_quadrature_points()[0];
        const double external_pressure_L =
          external_pressure({t, point, vid_L, cell->id()}, provider);
        const double external_pressure_R =
          external_pressure({t, point, vid_R, nb->id()}, provider);

        // Trace state
        double A_hat = 0.0, U_hat = 0.0;
        A_hat = y(face.trace.a_hat_dof);
        U_hat = y(face.trace.u_hat_dof);
        A_hat = std::max(A_hat, minimum_positive_area_);

        // Left HDG type flux residuals (face integrals with
        // interior state from left cell) numerical_flux is
        // designed for left/right states. The trace acts as the
        // exterior state; both physical fluxes use this half-face's
        // outward normal.
        const auto [FA_L, FU_L] =
          pressure_only ?
            numerical_external_pressure_flux(bn_L,
                                             bn_L,
                                             A_L,
                                             U_L,
                                             A_hat,
                                             U_hat,
                                             vid_L,
                                             vid_R,
                                             ad_L,
                                             ad_face,
                                             external_pressure_L,
                                             external_pressure_R) :
            numerical_flux(bn_L,
                           bn_L,
                           A_L,
                           U_L,
                           A_hat,
                           U_hat,
                           vid_L,
                           vid_R,
                           ad_L,
                           ad_face,
                           external_pressure_L,
                           external_pressure_R);

        // Right HDG type flux residuals (face integrals with
        // interior state from right cell)
        const auto [FA_R, FU_R] =
          pressure_only ?
            numerical_external_pressure_flux(bn_R,
                                             bn_R,
                                             A_R,
                                             U_R,
                                             A_hat,
                                             U_hat,
                                             vid_R,
                                             vid_L,
                                             ad_R,
                                             ad_face,
                                             external_pressure_R,
                                             external_pressure_L) :
            numerical_flux(bn_R,
                           bn_R,
                           A_R,
                           U_R,
                           A_hat,
                           U_hat,
                           vid_R,
                           vid_L,
                           ad_R,
                           ad_face,
                           external_pressure_R,
                           external_pressure_L);

        // Trace dofs
        const FaceTraceDof &td = face.trace;

        // HDG type transmission equations
        // sum of left and right fluxes must be zero
        F(td.a_hat_dof) += FA_L + FA_R;
        F(td.u_hat_dof) += FU_L + FU_R;
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_trace_boundary_equations(
    const double                    t,
    const VectorType               &y,
    VectorType                     &F,
    const ExternalPressureProvider *provider,
    const bool                      pressure_only)
  {
    TimerOutput::Scope timer(computing_timer,
                             "assemble_trace_boundary_equations");


    std::vector<types::global_dof_index> ldofs(
      fe_collection_.max_dofs_per_cell());
    std::vector<double> local_values(fe_collection_.max_dofs_per_cell());

    inflow_function.set_time(t);
    if (outlet_type == "Dirichlet")
      exact_solution.set_time(t);

    const auto terminal_pressures = terminal_external_pressures(t, provider);

    const GhostedReadAccess<VectorType> y_values(y);
    const GhostedReadAccess<VectorType> y_relevant_values(y_relevant);
    OwnedWriteAccess<VectorType>        F_values(F);
    // See assemble_trace_junction_equations().
    const bool reuse_states = &y == &y_relevant;

    AssertDimension(boundary_face_table_.size(), boundary_faces.size());
    for (unsigned int k = 0; k < boundary_faces.size(); ++k)
      {
        const auto        &face = boundary_faces[k];
        const auto        &info = boundary_face_table_[k];
        const auto        &cell = face.cell;
        const unsigned int f    = face.face_no;

        const unsigned int vid = cell->material_id();
        // The face quadrature point of a 1-D cell is its vertex.
        const Point<spacedim> point = cell->vertex(f);

        if (pressure_only)
          {
            if (info.linked)
              {
                double pressure =
                  external_pressure({t, point, vid, cell->id()}, provider);
                if (info.pc_dof == numbers::invalid_dof_index)
                  {
                    double conductance = 0., weighted_pressure = 0.;
                    for (const auto &[other, resistance] : *info.links)
                      {
                        conductance += 1. / resistance;
                        if (!rcr_pc_dof.count(other))
                          weighted_pressure +=
                            terminal_pressures.at(other) / resistance;
                      }
                    pressure -= weighted_pressure / conductance;
                  }
                F_values.add(face.a_hat_dof, pressure);
              }
            else if (info.rcr_active)
              F_values.add(face.a_hat_dof,
                           external_pressure({t, point, vid, cell->id()},
                                             provider));
            continue;
          }

        ldofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs);
        local_values.resize(ldofs.size());
        for (unsigned int j = 0; j < ldofs.size(); ++j)
          local_values[j] = y_relevant_values(ldofs[j]);
        const auto [A_cell, U_cell] =
          cell_end_values(cell, f, local_values.data());

        const double A_int     = std::max(A_cell, minimum_positive_area_);
        const double U_int     = U_cell;
        const double a_d_local = compute_a_d_at_face(cell, f);

        // Current face trace (from trace block of y)
        const double A_hat_cur = y_values(face.a_hat_dof);
        const double U_hat_cur = y_values(face.u_hat_dof);
        const double A_hat     = std::max(A_hat_cur, minimum_positive_area_);
        const auto   area_flux = [&]() {
          const double bn = f == 1 ? 1.0 : -1.0;
          return reuse_states ? numerical_flux(bn,
                                               bn,
                                               A_int,
                                               U_int,
                                               A_hat,
                                               U_hat_cur,
                                               vid,
                                               vid,
                                               a_d_local,
                                               a_d_local)[0] :
                                  numerical_area_flux(cell, f, y);
        };

        double res_A = 0.0, res_U = 0.0;

        if (info.closure == BoundaryClosure::dirichlet)
          {
            res_A = A_hat_cur - exact_solution.value(point, 0);
            res_U = U_hat_cur - exact_solution.value(point, 1);
          }
        else if (info.closure == BoundaryClosure::inflow)
          {
            const double Q_in = prescribed_inflow(t);
            const double W2_int =
              U_int - compute_invariant(A_int, vid, a_d_local);

            res_A = area_flux() + Q_in;
            res_U =
              (U_hat_cur - compute_invariant(A_hat, vid, a_d_local)) - W2_int;
          }
        else if (info.closure == BoundaryClosure::sealed)
          {
            const double sign = f == 1 ? 1. : -1.;
            res_A             = area_flux();
            res_U             = U_hat_cur +
                    sign * compute_invariant(A_hat, vid, a_d_local) - U_int -
                    sign * compute_invariant(A_int, vid, a_d_local);
          }
        else if (info.closure == BoundaryClosure::linked)
          {
            const double sign     = info.port->outward_sign;
            const double Q        = area_flux();
            const double pressure = compute_physical_pressure(
              A_hat, vid, a_d_local, t, point, cell->id());
            if (info.pc_dof != numbers::invalid_dof_index)
              res_A = pressure - info.rcr->R1 * Q - y_values(info.pc_dof);
            else
              {
                double conductance = 0., weighted_pressure = 0.;
                for (const auto &[other, resistance] : *info.links)
                  {
                    conductance += 1. / resistance;
                    weighted_pressure +=
                      terminal_pressure(other, y, terminal_pressures) /
                      resistance;
                  }
                res_A = pressure - (Q + weighted_pressure) / conductance;
              }
            res_U = U_hat_cur +
                    sign * compute_invariant(A_hat, vid, a_d_local) - U_int -
                    sign * compute_invariant(A_int, vid, a_d_local);
          }
        else if (info.closure == BoundaryClosure::rcr)
          {
            const auto  &rcr  = *info.rcr;
            const double sign = f == 1 ? 1. : -1.;
            const double Q    = area_flux();
            if (rcr.C > 0.0)
              {
                // const double Pc =
                // terminal_Pc_storage.at(bid); res_A =
                //   compute_pressure_value(A_hat, vid,
                //   a_d_local) - (rcr.R1 * Q + Pc);
                const double Pc = y_values(info.pc_dof);
                res_A           = compute_physical_pressure(
                          A_hat, vid, a_d_local, t, point, cell->id()) -
                        (rcr.R1 * Q + Pc);
              }
            else
              { // C=0: the two resistances remain in series.
                res_A = compute_physical_pressure(
                          A_hat, vid, a_d_local, t, point, cell->id()) -
                        ((rcr.R1 + rcr.R2) * Q + rcr.outlet_pressure(t));
              }
            res_U = U_hat_cur +
                    sign * compute_invariant(A_hat, vid, a_d_local) - U_int -
                    sign * compute_invariant(A_int, vid, a_d_local);
          }
        else // Reflection outlet
          {
            const double Rt = reflection_coefficient;
            const double W1_int =
              U_int + compute_invariant(A_int, vid, a_d_local);
            const double W2_tgt = -Rt * W1_int;

            res_A =
              (U_hat_cur + compute_invariant(A_hat, vid, a_d_local)) - W1_int;
            res_U =
              (U_hat_cur - compute_invariant(A_hat, vid, a_d_local)) - W2_tgt;
          }

        // A boundary face has exactly one incident cell, so its rows are
        // owned wherever that cell is owned.  Writing with `+=` into a
        // zeroed vector gives the same value as `=` and keeps the whole
        // residual on add semantics for a single compress().
        Assert(locally_owned_dofs_.is_element(face.a_hat_dof),
               ExcInternalError());
        F_values.add(face.a_hat_dof, res_A);
        F_values.add(face.u_hat_dof, res_U);
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_rcr_capacitor_equations(
    const VectorType    &y,
    const VectorType    &ydot,
    std::vector<double> &F,
    const double         t)
  {
    if (rcr_pc_dof.empty())
      return;

    const auto terminal_pressures = terminal_external_pressures(t);

    for (const auto &face : boundary_faces)
      {
        const auto        &cell = face.cell;
        const unsigned int f    = face.face_no;
        const auto         pit  = rcr_pc_dof.find(cell->face(f)->boundary_id());
        if (pit == rcr_pc_dof.end())
          continue;

        const types::global_dof_index pc_dof = pit->second;
        const auto &rcr = rcr_map.at(cell->face(f)->boundary_id());

        const auto   bid    = cell->face(f)->boundary_id();
        const double Q      = numerical_area_flux(cell, f, y);
        const double Pc     = y(pc_dof);
        const double Pc_dot = ydot(pc_dof);

        // C*Ṗc - Q + (Pc - P_out)/R2 = 0
        // Both the terminal cell and its capacitor row belong to this rank.
        double discharge = 0.;
        if (terminal_links.count(bid))
          {
            discharge = 0.;
            for (const auto &[other, resistance] : terminal_links.at(bid))
              discharge +=
                (Pc - terminal_pressure(other, y, terminal_pressures)) /
                resistance;
          }
        else
          discharge = (Pc - rcr.outlet_pressure(t)) / rcr.R2;
        Assert(locally_owned_dofs_.is_element(pc_dof), ExcInternalError());
        F[locally_owned_dofs_.index_within_set(pc_dof)] +=
          rcr.C * Pc_dot - Q + discharge;
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_trace_junction_equations(
    const double                    t,
    const VectorType               &y,
    VectorType                     &F,
    const ExternalPressureProvider *provider,
    const bool                      pressure_only)
  {
    TimerOutput::Scope timer(computing_timer,
                             "assemble_trace_junction_equations");

    if (junctions.empty())
      return;

    const double rho   = density;
    const double A_min = minimum_positive_area_;

    std::vector<types::global_dof_index> ldofs(
      fe_collection_.max_dofs_per_cell());
    std::vector<double> local_values(fe_collection_.max_dofs_per_cell());
    std::vector<double> A_int, U_int, c0, W;
    std::vector<double> A_hat, U_hat, c_hat;
    std::vector<int>    s;
    std::vector<types::global_dof_index> a_idx, u_idx;
    std::vector<double>                  a_d, area_flux;

    const GhostedReadAccess<VectorType> y_values(y);
    const GhostedReadAccess<VectorType> y_relevant_values(y_relevant);
    OwnedWriteAccess<VectorType>        F_values(F);
    // The area flux reads y, the cell states read y_relevant: identical in
    // assemble_residual(), where both refer to the same vector.
    const bool reuse_states = &y == &y_relevant;

    for (const auto &J : junctions)
      {
        const unsigned int K = J.n_vessels();

        // Reuse per-vessel storage across junctions of different sizes.
        A_int.resize(K);
        U_int.resize(K);
        c0.resize(K);
        W.resize(K);
        A_hat.resize(K);
        U_hat.resize(K);
        c_hat.resize(K);
        s.resize(K);
        a_idx.resize(K);
        u_idx.resize(K);
        a_d.resize(K);
        area_flux.resize(K);

        for (unsigned int i = 0; i < K; ++i)
          {
            const auto        &hf  = J.half_faces[i];
            const unsigned int vid = hf.cell->material_id();

            // Gather the junction state in coupled system numbering.
            ldofs.resize(hf.cell->get_fe().n_dofs_per_cell());
            hf.cell->get_dof_indices(ldofs);
            local_values.resize(ldofs.size());
            for (unsigned int j = 0; j < ldofs.size(); ++j)
              local_values[j] = y_relevant_values(ldofs[j]);
            const auto [A_cell, U_cell] =
              cell_end_values(hf.cell, hf.face_no, local_values.data());

            A_int[i] = std::max(A_cell, A_min);
            U_int[i] = U_cell;
            s[i]     = hf.orientation; // +1 if junction is at face 1
                                       // (right end)
            const double a_d_face = compute_a_d_at_face(hf.cell, hf.face_no);
            a_d[i]                = a_d_face;
            c0[i]                 = compute_wave_speed(a_d_face, vid, a_d_face);

            // Outgoing Riemann invariant from cell i toward the
            // junction
            W[i] = U_int[i] + static_cast<double>(s[i]) *
                                compute_invariant(A_int[i], vid, a_d_face);

            // Trace DOF indices and current trace values (from
            // trace block of y)
            // const FaceTraceDof &td =
            //   face_dof_map.at(canonical_face_key(hf.cell, hf.face_no));
            // std::cout << "Rank " << this_mpi_process
            //           << " owned=" << hf.cell->is_locally_owned()
            //           << " ghost=" << hf.cell->is_ghost()
            //           << " artificial=" << hf.cell->is_artificial() <<
            //           std::endl;
            // const auto key = canonical_face_key(hf.cell, hf.face_no);

            // auto it = face_dof_map.find(key);

            // if (it == face_dof_map.end())
            //   {
            //     std::cout << "Rank " << this_mpi_process << " missing face
            //     key
            //     "
            //               << key.first << " " << key.second << std::endl;

            //     std::abort();
            //   }

            // const FaceTraceDof &td = it->second;

            // a_idx[i] = td.a_hat_dof;
            // u_idx[i] = td.u_hat_dof;
            const auto [a_hat_dof, u_hat_dof] =
              face_trace_dofs(ldofs, hf.face_no);

            a_idx[i] = a_hat_dof;
            u_idx[i] = u_hat_dof;

            A_hat[i]        = std::max(y_values(a_idx[i]), A_min);
            U_hat[i]        = y_values(u_idx[i]);
            c_hat[i]        = compute_wave_speed(A_hat[i], vid, a_d_face);
            const double bn = hf.face_no == 1 ? 1.0 : -1.0;
            area_flux[i]    = reuse_states ?
                                numerical_flux(bn,
                                            bn,
                                            A_int[i],
                                            U_int[i],
                                            A_hat[i],
                                            U_hat[i],
                                            vid,
                                            vid,
                                            a_d_face,
                                            a_d_face)[0] :
                                numerical_area_flux(hf.cell, hf.face_no, y);
          }

        if (pressure_only)
          {
            const double external_pressure_0 =
              external_pressure({t,
                                 J.location,
                                 J.half_faces[0].cell->material_id(),
                                 J.half_faces[0].cell->id()},
                                provider);
            for (unsigned int i = 1; i < K; ++i)
              if (locally_owned_dofs_.is_element(u_idx[i - 1]))
                {
                  const double external_pressure_i =
                    external_pressure({t,
                                       J.location,
                                       J.half_faces[i].cell->material_id(),
                                       J.half_faces[i].cell->id()},
                                      provider);
                  F_values.add(u_idx[i - 1],
                               (external_pressure_0 - external_pressure_i) /
                                 rho);
                }
            continue;
          }

        // (a) Mass conservation -> row a_idx[0].
        //
        // The 2K rows of a junction are spread over its K half-faces, so a
        // junction cut by a subdomain boundary has its rows split between the
        // two ranks.  Each rank writes only the rows it owns and reads the
        // other vessels' states from its ghost layer, which is complete here
        // because the layer is vertex-adjacent.  No reduction closes these
        // equations.
        if (locally_owned_dofs_.is_element(a_idx[0]))
          {
            double mass_res = 0.0;
            for (unsigned int i = 0; i < K; ++i)
              mass_res += area_flux[i];
            F_values.add(a_idx[0], mass_res);
          }

        // (b) Total-head continuity: H_0 − H_i = 0 -> rows
        // u_idx[0..K−2]
        {
          const double a_d0 = a_d[0];
          const double H0 =
            0.5 * gamma * U_hat[0] * U_hat[0] +
            compute_physical_pressure(A_hat[0],
                                      J.half_faces[0].cell->material_id(),
                                      a_d0,
                                      t,
                                      J.location,
                                      J.half_faces[0].cell->id()) /
              rho;

          for (unsigned int i = 1; i < K; ++i)
            {
              const double a_di = a_d[i];
              const double Hi =
                0.5 * gamma * U_hat[i] * U_hat[i] +
                compute_physical_pressure(A_hat[i],
                                          J.half_faces[i].cell->material_id(),
                                          a_di,
                                          t,
                                          J.location,
                                          J.half_faces[i].cell->id()) /
                  rho;

              if (locally_owned_dofs_.is_element(u_idx[i - 1]))
                F_values.add(u_idx[i - 1], H0 - Hi);
            }
        }

        // (c) Riemann compatibility: U_hat_i + s_i*4(c_hat_i−c0_i)
        // − W_i = 0
        //     vessel 0 -> row u_idx[K−1]
        //     vessel i>=1 -> row a_idx[i]
        for (unsigned int i = 0; i < K; ++i)
          {
            const double compatibility_res =
              U_hat[i] +
              static_cast<double>(s[i]) *
                compute_invariant(A_hat[i],
                                  J.half_faces[i].cell->material_id(),
                                  a_d[i]) -
              W[i];

            const types::global_dof_index row =
              (i == 0) ? u_idx[K - 1] : a_idx[i];

            if (locally_owned_dofs_.is_element(row))
              F_values.add(row, compatibility_res);
          }
      }
  }


  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_trace_continuity_equations(
    const double                    t,
    const VectorType               &y,
    VectorType                     &F,
    const ExternalPressureProvider *provider,
    const bool                      pressure_only)
  {
    TimerOutput::Scope                  timer(computing_timer,
                             "assemble_trace_continuity_equations");
    const GhostedReadAccess<VectorType> y_values(y);
    OwnedWriteAccess<VectorType>        F_values(F);
    for (const auto &p : trace_continuity_pairs)
      {
        Assert(locally_owned_dofs_.is_element(p.a_dup), ExcInternalError());
        if (interior_transmission == InteriorTransmission::state)
          {
            if (!pressure_only)
              {
                F_values.add(p.a_dup, y_values(p.a_dup) - y_values(p.a_canon));
                F_values.add(p.u_dup, y_values(p.u_dup) - y_values(p.u_canon));
              }
          }
        else if (interior_transmission == InteriorTransmission::flux)
          {
            const auto  &duplicate = p.duplicate_cell;
            const auto  &canonical = p.canonical_cell;
            const double ad_d =
              compute_a_d_at_face(duplicate, p.duplicate_face_no);
            const double ad_c =
              compute_a_d_at_face(canonical, p.canonical_face_no);
            const double reference_speed =
              compute_wave_speed(ad_c, canonical->material_id(), ad_c);
            AssertThrow(std::isfinite(reference_speed) && reference_speed > 0.,
                        ExcMessage("Interior transmission requires a finite "
                                   "positive reference wave speed."));
            const double pressure_d =
              external_pressure({t,
                                 duplicate->vertex(p.duplicate_face_no),
                                 duplicate->material_id(),
                                 duplicate->id()},
                                provider);
            const double pressure_c =
              external_pressure({t,
                                 canonical->vertex(p.canonical_face_no),
                                 canonical->material_id(),
                                 canonical->id()},
                                provider);
            double head_difference = (pressure_d - pressure_c) / density;
            if (!pressure_only)
              {
                const double a_d = std::max(static_cast<double>(y[p.a_dup]),
                                            minimum_positive_area_);
                const double a_c = std::max(static_cast<double>(y[p.a_canon]),
                                            minimum_positive_area_);
                const double u_d = y[p.u_dup], u_c = y[p.u_canon];
                F_values.add(p.a_dup,
                             (a_d * u_d - a_c * u_c) / reference_speed);
                head_difference +=
                  .5 * (u_d * u_d - u_c * u_c) +
                  (compute_pressure_value(a_d, duplicate->material_id(), ad_d) -
                   compute_pressure_value(a_c,
                                          canonical->material_id(),
                                          ad_c)) /
                    density;
              }
            F_values.add(p.u_dup, head_difference / reference_speed);
          }
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_jacobian_trace_continuity_block()
  {
    TimerOutput::Scope timer(computing_timer,
                             "assemble_jacobian_trace_continuity_block");
    if (interior_transmission == InteriorTransmission::state)
      {
        jacobian_sink_.add(1., state_trace_continuity_matrix_);
        return;
      }
    for (const auto &p : trace_continuity_pairs)
      {
        if (interior_transmission == InteriorTransmission::flux)
          {
            const double ad_c =
              compute_a_d_at_face(p.canonical_cell, p.canonical_face_no);
            const double reference_speed =
              compute_wave_speed(ad_c, p.canonical_cell->material_id(), ad_c);
            AssertThrow(std::isfinite(reference_speed) && reference_speed > 0.,
                        ExcMessage("Interior transmission requires a finite "
                                   "positive reference wave speed."));
            for (unsigned int side = 0; side < 2; ++side)
              {
                const auto &cell =
                  side == 0 ? p.duplicate_cell : p.canonical_cell;
                const auto face =
                  side == 0 ? p.duplicate_face_no : p.canonical_face_no;
                const auto   a_column = side == 0 ? p.a_dup : p.a_canon;
                const auto   u_column = side == 0 ? p.u_dup : p.u_canon;
                const double sign     = side == 0 ? 1. : -1.;
                const double raw_area = y_relevant[a_column];
                const double area = std::max(raw_area, minimum_positive_area_);
                const double u    = y_relevant[u_column];
                const double active =
                  raw_area > minimum_positive_area_ ? 1. : 0.;
                const double factor = sign / reference_speed;
                const double ad     = compute_a_d_at_face(cell, face);
                jacobian_sink_.add(p.a_dup, a_column, factor * u * active);
                jacobian_sink_.add(p.a_dup, u_column, factor * area);
                jacobian_sink_.add(
                  p.u_dup,
                  a_column,
                  factor * active *
                    compute_pressure_derivative(area, cell->material_id(), ad) /
                    density);
                jacobian_sink_.add(p.u_dup, u_column, factor * u);
              }
          }
      }
  }

  // ============================================================================
  // assemble_residual
  //
  // IDA's F(t, y, ydot) = 0. Reads go through the ghosted vectors filled by
  // update_ghosted_vectors(). Assemble all contributions in an owned-row
  // buffer, then write and compress the output once. This avoids mixing
  // backend-specific matrix-action state with vector add operations.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_residual(const double      t,
                                                    const VectorType &y,
                                                    const VectorType &ydot,
                                                    VectorType       &residual)
  {
    TimerOutput::Scope timer(computing_timer, "assemble_residual");
    if (verbosity > 1)
      {
        deallog.push("assemble_residual");
        deallog << "t=" << t << std::endl;
      }

    update_ghosted_vectors(y);

    // ---- raw residuals R(y) -------------------------------------------------
    residual_F = 0.0;
    assemble_cell_residuals(t, y_relevant, residual_F);
    assemble_trace_interior_equations(t, y_relevant, residual_F);
    assemble_trace_boundary_equations(t, y_relevant, residual_F);
    assemble_trace_junction_equations(t, y_relevant, residual_F);
    assemble_trace_continuity_equations(t, y_relevant, residual_F);
    residual_F.compress(VectorOperation::add);

    // The fixed cell mass has zero trace/capacitor rows. Keep the sparse
    // matrix action separate from the output vector: PETSc and Trilinos have
    // different assembly-state rules for subsequent vector operations.
    if (mass_action_.size() != residual_F.size())
      mass_action_.reinit(locally_owned_dofs_, mpi_communicator_);
    cell_mass_matrix_.vmult(mass_action_, ydot);

    std::vector<double> residual_values(locally_owned_dofs_.n_elements());
    {
      const GhostedReadAccess<VectorType> mass_values(mass_action_);
      const GhostedReadAccess<VectorType> F_values(residual_F);
      unsigned int                        k = 0;
      for (const auto row : locally_owned_dofs_)
        residual_values[k++] = mass_values(row) - F_values(row);
    }

    // RCR capacitor rows: differential, written directly in M*ydot - R form.
    assemble_rcr_capacitor_equations(y_relevant, ydot, residual_values, t);


    {
      OwnedWriteAccess<VectorType> residual_values_out(residual);
      unsigned int                 k = 0;
      for (const auto row : locally_owned_dofs_)
        residual_values_out.set(row, residual_values[k++]);
    }
    residual.compress(VectorOperation::insert);
    if (verbosity > 1)
      deallog.pop();
  }

  template <int dim, int spacedim>
  typename BloodFlowSystem<dim, spacedim>::WallExchangePressure
  BloodFlowSystem<dim, spacedim>::wall_exchange_pressure(
    const WallExchangePoint &point,
    const VectorType        &state) const
  {
    const auto &cell = point.cell;
    Assert(cell->is_locally_owned() && cell->id() == point.location.cell_id,
           ExcInternalError());
    const auto &table = end_shape_values_[cell->active_fe_index()];
    const auto  n_q   = cell_quadrature_points_.size();
    AssertIndexRange(point.quadrature_index, n_q);
    std::vector<types::global_dof_index> indices(
      cell->get_fe().n_dofs_per_cell());
    cell->get_dof_indices(indices);
    const auto reference = compute_a_d_at_point(cell, point.location.point);
    WallExchangePressure                result;
    double                              area = 0.;
    const GhostedReadAccess<VectorType> values(state);
    for (unsigned int i = 0; i < indices.size(); ++i)
      if (table.component[i] == 0)
        {
          const auto phi = table.value[i * n_q + point.quadrature_index];
          area += phi * values(indices[i]);
          result.area_derivative.emplace_back(indices[i], phi);
        }
    result.value =
      compute_pressure_value(std::max(area, minimum_positive_area_),
                             cell->material_id(),
                             reference);
    const double derivative =
      area > minimum_positive_area_ ?
        compute_pressure_derivative(area, cell->material_id(), reference) :
        0.;
    for (auto &[index, phi] : result.area_derivative)
      phi *= derivative;
    return result;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::visit_wall_exchange_points(
    const double                                          time,
    const std::function<void(const WallExchangePoint &)> &visit) const
  {
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto start = cell->vertex(0);
          const auto edge  = cell->vertex(1) - start;
          for (unsigned int q = 0; q < cell_quadrature_points_.size(); ++q)
            visit({cell,
                   {time,
                    start + cell_quadrature_points_[q] * edge,
                    cell->material_id(),
                    cell->id()},
                   cell_quadrature_weights_[q] * edge.norm(),
                   q});
        }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::add_wall_exchange_residual(
    const double                time,
    const VectorType           &state,
    const WallExchangeProvider &exchange,
    VectorType                 &destination) const
  {
    assemble_wall_exchange(time, state, exchange, &destination, {}, {}, {});
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::visit_wall_exchange_jacobian(
    const double                     time,
    const VectorType                &state,
    const WallExchangeProvider      &exchange,
    const WallExchangeBasisProvider &exchange_basis,
    const WallExchangeEntryVisitor  &native,
    const WallExchangeEntryVisitor  &coupled) const
  {
    AssertThrow(static_cast<bool>(exchange_basis) == static_cast<bool>(coupled),
                ExcMessage(
                  "Exchange derivatives require both basis and visitor."));
    assemble_wall_exchange(
      time, state, exchange, nullptr, exchange_basis, native, coupled);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_wall_exchange(
    const double                     time,
    const VectorType                &state,
    const WallExchangeProvider      &exchange,
    VectorType                      *destination,
    const WallExchangeBasisProvider &exchange_basis,
    const WallExchangeEntryVisitor  &native,
    const WallExchangeEntryVisitor  &coupled) const
  {
    AssertThrow(exchange, ExcMessage("A wall exchange provider is required."));
    Assert(state.locally_owned_elements() == locally_owned_dofs_,
           ExcInternalError());
    Assert(!destination ||
             destination->locally_owned_elements() == locally_owned_dofs_,
           ExcInternalError());

    std::optional<OwnedWriteAccess<VectorType>> output;
    if (destination)
      output.emplace(*destination);
    const GhostedReadAccess<VectorType> values(state);
    const bool                          velocity_correction =
      wall_exchange_momentum == "zero_axial_momentum";
    const unsigned int                   n_q = cell_quadrature_points_.size();
    std::vector<types::global_dof_index> indices;
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto   start  = cell->vertex(0);
          const auto   edge   = cell->vertex(1) - start;
          const double length = edge.norm();
          const auto  &table  = end_shape_values_[cell->active_fe_index()];
          indices.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(indices);
          for (unsigned int q = 0; q < n_q; ++q)
            {
              const WallExchangePoint point{
                cell,
                {time,
                 start + cell_quadrature_points_[q] * edge,
                 cell->material_id(),
                 cell->id()},
                cell_quadrature_weights_[q] * length,
                q};
              const double psi = exchange(point);
              double       A   = 0.;
              double       U   = 0.;
              if (velocity_correction)
                for (unsigned int i = 0; i < indices.size(); ++i)
                  {
                    const double phi = table.value[i * n_q + q];
                    if (table.component[i] == 0)
                      A += phi * values(indices[i]);
                    else if (table.component[i] == 1)
                      U += phi * values(indices[i]);
                  }
              const double denominator = std::max(A, minimum_positive_area_);
              const auto   basis       = exchange_basis ?
                                           exchange_basis(point) :
                                           decltype(exchange_basis(point)){};
              for (unsigned int i = 0; i < indices.size(); ++i)
                {
                  const auto component = table.component[i];
                  if (component > 1 || (component == 1 && !velocity_correction))
                    continue;
                  const double test = point.weight * table.value[i * n_q + q];
                  const double sensitivity =
                    component == 0 ? test : -U / denominator * test;
                  if (destination)
                    output->add(indices[i], sensitivity * psi);
                  if (coupled)
                    for (const auto &[column, value] : basis)
                      coupled(indices[i], column, sensitivity * value);
                  if (native && component == 1)
                    for (unsigned int j = 0; j < indices.size(); ++j)
                      {
                        const double trial = table.value[j * n_q + q];
                        if (table.component[j] == 0 &&
                            A > minimum_positive_area_)
                          native(indices[i],
                                 indices[j],
                                 U * psi / (denominator * denominator) * trial *
                                   test);
                        else if (table.component[j] == 1)
                          native(indices[i],
                                 indices[j],
                                 -psi / denominator * trial * test);
                      }
                }
            }
        }
    output.reset();
    if (destination)
      destination->compress(VectorOperation::add);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::add_external_pressure_residual(
    const double                    t,
    const VectorType               &y,
    const ExternalPressureProvider &provider,
    VectorType                     &destination) const
  {
    TimerOutput::Scope timer(computing_timer, "add_external_pressure_residual");
    AssertThrow(provider,
                ExcMessage("An external-pressure provider cannot be empty."));
    AssertDimension(destination.size(), n_total_dofs);

    auto *self = const_cast<BloodFlowSystem *>(this);
    self->update_ghosted_vectors(y);
    residual_F = 0.0;
    self->assemble_cell_residuals(t, y_relevant, residual_F, &provider, true);
    self->assemble_trace_interior_equations(
      t, y_relevant, residual_F, &provider, true);
    self->assemble_trace_boundary_equations(
      t, y_relevant, residual_F, &provider, true);
    self->assemble_trace_junction_equations(
      t, y_relevant, residual_F, &provider, true);
    self->assemble_trace_continuity_equations(
      t, y_relevant, residual_F, &provider, true);
    residual_F.compress(VectorOperation::add);

    // The native residual is F = M*ydot - R.  The pressure-only routines
    // assemble their contribution to the raw R vector, so this is the exact
    // additive pressure contribution to F. Trace-continuity rows have no
    // prescribed-pressure term. Connected capacitor rows also see downstream
    // external pressure when their neighbour has no capacitor unknown.
    const unsigned int n_dofs = fe_collection_.max_dofs_per_cell();
    std::vector<types::global_dof_index> ldofs(n_dofs);
    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;
        ldofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs);
        for (const auto dof : ldofs)
          destination(dof) -= residual_F(dof);
      }
    if (!rcr_pc_dof.empty() && !terminal_links.empty())
      {
        const auto terminal_pressures =
          terminal_external_pressures(t, &provider);
        for (const auto &face : boundary_faces)
          {
            const auto bid = face.cell->face(face.face_no)->boundary_id();
            const auto pc  = rcr_pc_dof.find(bid);
            if (pc == rcr_pc_dof.end() || !terminal_links.count(bid))
              continue;
            for (const auto &[other, resistance] : terminal_links.at(bid))
              if (!rcr_pc_dof.count(other))
                destination(pc->second) -=
                  terminal_pressures.at(other) / resistance;
          }
      }
    destination.compress(VectorOperation::add);
  }


  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::visit_external_pressure_jacobian(
    const double                                t,
    const VectorType                           &y,
    const ExternalPressureBasisProvider        &provider,
    const ExternalPressureJacobianEntryVisitor &visitor) const
  {
    TimerOutput::Scope timer(computing_timer,
                             "visit_external_pressure_jacobian");
    AssertThrow(provider && visitor,
                ExcMessage(
                  "Pressure basis and entry callbacks cannot be empty."));
    update_ghosted_vectors(y);

    const auto basis = [&](const PressureEvaluationPoint &point) {
      auto entries = provider(point);
      for (const auto &[column, value] : entries)
        AssertThrow(column != numbers::invalid_dof_index &&
                      std::isfinite(value),
                    ExcMessage("Invalid external-pressure basis entry."));
      return entries;
    };
    const auto emit = [&](const types::global_dof_index row,
                          const ExternalPressureBasis  &entries,
                          const double                  coefficient) {
      if (coefficient == 0. || !locally_owned_dofs_.is_element(row))
        return;
      AssertThrow(std::isfinite(coefficient),
                  ExcMessage("Nonfinite external-pressure derivative."));
      for (const auto &[column, value] : entries)
        if (value != 0.)
          visitor(row, column, coefficient * value);
    };

    // As with terminal_external_pressures(), sample distant endpoints on
    // their native owners; field-backed providers need no global FE lookup.
    std::map<types::boundary_id, ExternalPressureBasis> local_terminals,
      terminal_basis;
    std::string error;
    try
      {
        for (const auto &[bid, port] : terminal_ports)
          if (locally_owned_dofs_.is_element(port.area))
            local_terminals.emplace(
              bid, basis({t, port.point, port.vessel, port.cell_id}));
      }
    catch (const std::exception &exception)
      {
        error = exception.what();
      }
    for (const auto &message :
         Utilities::MPI::all_gather(mpi_communicator_, error))
      AssertThrow(message.empty(), ExcMessage(message));
    for (const auto &part :
         Utilities::MPI::all_gather(mpi_communicator_, local_terminals))
      terminal_basis.insert(part.begin(), part.end());
    AssertDimension(terminal_basis.size(), terminal_ports.size());

    const FEValuesExtractors::Scalar area(0), velocity(1), trace_area(2),
      trace_velocity(3);
    const QGauss<dim>     cell_quadrature(std::max(fe_degree, 1u) + 1);
    const QGauss<dim - 1> cell_face_quadrature(std::max(fe_degree, 1u) + 1);
    hp::FEValues<dim, spacedim>     cell_values(fe_collection_,
                                            hp::QCollection<dim>(
                                              cell_quadrature),
                                            update_values | update_gradients |
                                              update_quadrature_points |
                                              update_JxW_values);
    hp::FEFaceValues<dim, spacedim> cell_face_values(
      fe_collection_,
      hp::QCollection<dim - 1>(cell_face_quadrature),
      update_values | update_normal_vectors | update_quadrature_points |
        update_JxW_values);
    std::vector<types::global_dof_index> indices;

    // F = M*ydot - R: negate the volume term and reverse the sign of
    // the numerical flux subtracted by the cell's raw R assembly.
    for (const auto &cell : dof_handler_.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          indices.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(indices);
          cell_values.reinit(cell);
          const auto &fev       = cell_values.get_present_fe_values();
          const auto  direction = compute_directional_vector(cell);
          for (unsigned int q = 0; q < cell_quadrature.size(); ++q)
            {
              const auto weights = basis(
                {t, fev.quadrature_point(q), cell->material_id(), cell->id()});
              for (unsigned int i = 0; i < indices.size(); ++i)
                if (cell->get_fe().system_to_component_index(i).first == 1)
                  emit(indices[i],
                       weights,
                       -(direction * fev[velocity].gradient(i, q)) *
                         fev.JxW(q) / density);
            }
          for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
            {
              cell_face_values.reinit(cell, f);
              const auto &fef = cell_face_values.get_present_fe_values();
              std::vector<double> a(cell_face_quadrature.size()),
                u(cell_face_quadrature.size()), at(cell_face_quadrature.size()),
                ut(cell_face_quadrature.size());
              fef[area].get_function_values(y_relevant, a);
              fef[velocity].get_function_values(y_relevant, u);
              fef[trace_area].get_function_values(y_relevant, at);
              fef[trace_velocity].get_function_values(y_relevant, ut);
              const double ad = compute_a_d_at_face(cell, f);
              for (unsigned int q = 0; q < cell_face_quadrature.size(); ++q)
                {
                  const double bn =
                    compute_tangent_normal_product(cell, fef.normal_vector(q));
                  const auto flux = numerical_external_pressure_flux(
                    bn,
                    bn,
                    std::max(a[q], minimum_positive_area_),
                    u[q],
                    std::max(at[q], minimum_positive_area_),
                    ut[q],
                    cell->material_id(),
                    cell->material_id(),
                    ad,
                    ad,
                    1.,
                    1.);
                  const auto weights = basis({t,
                                              fef.quadrature_point(q),
                                              cell->material_id(),
                                              cell->id()});
                  for (unsigned int i = 0; i < indices.size(); ++i)
                    {
                      const auto component =
                        cell->get_fe().system_to_component_index(i).first;
                      if (component < 2)
                        emit(indices[i],
                             weights,
                             (component == 0 ? flux[0] : flux[1]) *
                               fef.shape_value(i, q) * fef.JxW(q));
                    }
                }
            }
        }

    const QGauss<dim - 1>           face_quadrature(1);
    hp::FEFaceValues<dim, spacedim> face_values(
      fe_collection_,
      hp::QCollection<dim - 1>(face_quadrature),
      update_values | update_normal_vectors | update_quadrature_points);
    if (interior_transmission == InteriorTransmission::state)
      {
        for (const auto &face : interior_faces)
          {
            const double ad = compute_a_d_at_face(face.cell, face.face_no);
            const double at =
              std::max(static_cast<double>(y_relevant[face.trace.a_hat_dof]),
                       minimum_positive_area_);
            const double ut = y_relevant[face.trace.u_hat_dof];
            for (unsigned int side = 0; side < 2; ++side)
              {
                const auto &cell  = side == 0 ? face.cell : face.neighbor;
                const auto &other = side == 0 ? face.neighbor : face.cell;
                const unsigned int f =
                  side == 0 ? face.face_no : face.neighbor_face_no;
                face_values.reinit(cell, f);
                const auto         &fef = face_values.get_present_fe_values();
                std::vector<double> a(1), u(1);
                fef[area].get_function_values(y_relevant, a);
                fef[velocity].get_function_values(y_relevant, u);
                const double bn =
                  compute_interior_tangent_normal_product(cell,
                                                          fef.normal_vector(0));
                const auto left = numerical_external_pressure_flux(
                  bn,
                  bn,
                  std::max(a[0], minimum_positive_area_),
                  u[0],
                  at,
                  ut,
                  cell->material_id(),
                  other->material_id(),
                  ad,
                  ad,
                  1.,
                  0.);
                const auto right = numerical_external_pressure_flux(
                  bn,
                  bn,
                  std::max(a[0], minimum_positive_area_),
                  u[0],
                  at,
                  ut,
                  cell->material_id(),
                  other->material_id(),
                  ad,
                  ad,
                  0.,
                  1.);
                const auto point = fef.quadrature_point(0);
                const auto own_basis =
                  basis({t, point, cell->material_id(), cell->id()});
                const auto other_basis =
                  basis({t, point, other->material_id(), other->id()});
                emit(face.trace.a_hat_dof, own_basis, -left[0]);
                emit(face.trace.u_hat_dof, own_basis, -left[1]);
                emit(face.trace.a_hat_dof, other_basis, -right[0]);
                emit(face.trace.u_hat_dof, other_basis, -right[1]);
              }
          }
      }

    else if (interior_transmission == InteriorTransmission::flux)
      {
        for (const auto &face : interior_faces)
          for (unsigned int side = 0; side < 2; ++side)
            {
              const auto &cell = side == 0 ? face.cell : face.neighbor;
              const auto  f = side == 0 ? face.face_no : face.neighbor_face_no;
              face_values.reinit(cell, f);
              const auto  &fev = face_values.get_present_fe_values();
              const double bn =
                compute_tangent_normal_product(cell, fev.normal_vector(0));
              // With equal own-side pressure arguments every flux family has
              // the same state-independent momentum offset n*p/rho.
              emit(face.trace.u_hat_dof,
                   basis({t,
                          fev.quadrature_point(0),
                          cell->material_id(),
                          cell->id()}),
                   -bn / density);
            }
        for (const auto &p : trace_continuity_pairs)
          {
            const auto  &duplicate = p.duplicate_cell;
            const auto  &canonical = p.canonical_cell;
            const double ad =
              compute_a_d_at_face(canonical, p.canonical_face_no);
            const double reference_speed =
              compute_wave_speed(ad, canonical->material_id(), ad);
            AssertThrow(std::isfinite(reference_speed) && reference_speed > 0.,
                        ExcMessage("Interior transmission requires a finite "
                                   "positive reference wave speed."));
            emit(p.u_dup,
                 basis({t,
                        duplicate->vertex(p.duplicate_face_no),
                        duplicate->material_id(),
                        duplicate->id()}),
                 -1. / (density * reference_speed));
            emit(p.u_dup,
                 basis({t,
                        canonical->vertex(p.canonical_face_no),
                        canonical->material_id(),
                        canonical->id()}),
                 1. / (density * reference_speed));
          }
      }

    for (const auto &face : boundary_faces)
      {
        const auto &cell = face.cell;
        const auto  bid  = cell->face(face.face_no)->boundary_id();
        face_values.reinit(cell, face.face_no);
        const auto point =
          face_values.get_present_fe_values().quadrature_point(0);
        if (terminal_links.count(bid))
          {
            emit(face.a_hat_dof,
                 basis({t, point, cell->material_id(), cell->id()}),
                 -1.);
            if (!rcr_pc_dof.count(bid))
              {
                double conductance = 0.;
                for (const auto &[other, resistance] : terminal_links.at(bid))
                  conductance += 1. / resistance;
                for (const auto &[other, resistance] : terminal_links.at(bid))
                  if (!rcr_pc_dof.count(other))
                    emit(face.a_hat_dof,
                         terminal_basis.at(other),
                         1. / (resistance * conductance));
              }
          }
        else if (outlet_type == "RCR" && rcr_map.count(bid) &&
                 (rcr_map.at(bid).R1 > 0. || rcr_map.at(bid).R2 > 0.))
          emit(face.a_hat_dof,
               basis({t, point, cell->material_id(), cell->id()}),
               -1.);

        const auto pc = rcr_pc_dof.find(bid);
        if (pc != rcr_pc_dof.end() && terminal_links.count(bid))
          for (const auto &[other, resistance] : terminal_links.at(bid))
            if (!rcr_pc_dof.count(other))
              emit(pc->second, terminal_basis.at(other), -1. / resistance);
      }

    for (const auto &junction : junctions)
      {
        const auto &first       = junction.half_faces[0];
        const auto  first_basis = basis(
          {t, junction.location, first.cell->material_id(), first.cell->id()});
        for (unsigned int i = 1; i < junction.n_vessels(); ++i)
          {
            const auto &previous = junction.half_faces[i - 1];
            indices.resize(previous.cell->get_fe().n_dofs_per_cell());
            previous.cell->get_dof_indices(indices);
            const auto  row = face_trace_dofs(indices, previous.face_no).second;
            const auto &current = junction.half_faces[i];
            emit(row, first_basis, -1. / density);
            emit(row,
                 basis({t,
                        junction.location,
                        current.cell->material_id(),
                        current.cell->id()}),
                 1. / density);
          }
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::add_external_pressure_state_jacobian(
    const double                    t,
    const VectorType               &y,
    const ExternalPressureProvider &provider,
    MatrixType                     &destination) const
  {
    TimerOutput::Scope timer(computing_timer,
                             "add_external_pressure_state_jacobian");
    AssertThrow(provider,
                ExcMessage("An external-pressure provider cannot be empty."));
    AssertDimension(destination.m(), n_total_dofs);
    AssertDimension(destination.n(), n_total_dofs);
    if (interior_transmission == InteriorTransmission::flux)
      {
        // Cell and canonical half-fluxes use equal own-side pressure
        // arguments, so their prescribed-pressure offsets are n*p/rho.
        // The duplicate head equation is also linear in fixed pressure.
        destination.compress(VectorOperation::add);
        return;
      }
    if (numerical_flux_type == NumericalFluxType::HLL)
      {
        auto *self = const_cast<BloodFlowSystem *>(this);
        self->update_ghosted_vectors(y);
        const FEValuesExtractors::Scalar area(0), velocity(1);
        const QGauss<dim - 1>            quadrature(1);
        hp::FEFaceValues<dim, spacedim>  values(
          fe_collection_,
          hp::QCollection<dim - 1>(quadrature),
          update_values | update_normal_vectors | update_quadrature_points);
        const double area_floor = minimum_positive_area_;
        for (const auto &face : interior_faces)
          {
            const double raw_trace_area = y_relevant[face.trace.a_hat_dof];
            const double trace_area     = std::max(raw_trace_area, area_floor);
            const double trace_velocity = y_relevant[face.trace.u_hat_dof];
            const double reference_area =
              compute_a_d_at_face(face.cell, face.face_no);
            for (unsigned int side = 0; side < 2; ++side)
              {
                const auto &cell  = side == 0 ? face.cell : face.neighbor;
                const auto &other = side == 0 ? face.neighbor : face.cell;
                const unsigned int f =
                  side == 0 ? face.face_no : face.neighbor_face_no;
                values.reinit(cell, f);
                const auto         &fev = values.get_present_fe_values();
                std::vector<double> a(1), u(1);
                fev[area].get_function_values(y_relevant, a);
                fev[velocity].get_function_values(y_relevant, u);
                const double cell_area = std::max(a[0], area_floor);
                const double bn = compute_interior_tangent_normal_product(
                  cell, fev.get_normal_vectors()[0]);
                const auto  &point = fev.quadrature_point(0);
                const double p_cell =
                  external_pressure({t, point, cell->material_id(), cell->id()},
                                    &provider);
                const double p_other = external_pressure(
                  {t, point, other->material_id(), other->id()}, &provider);
                const double c_cell  = compute_wave_speed(cell_area,
                                                         cell->material_id(),
                                                         reference_area);
                const double c_trace = compute_wave_speed(trace_area,
                                                          other->material_id(),
                                                          reference_area);
                const double c       = .5 * (c_cell + c_trace),
                             mean_u  = .5 * bn * (u[0] + trace_velocity);
                // In a supersonic branch the fixed pressure flux comes from
                // one side and its state derivative is zero.
                if (mean_u - c >= 0. || mean_u + c <= 0.)
                  continue;
                const double cell_dc =
                  a[0] > area_floor ?
                    compute_wave_speed_derivative(cell_area,
                                                  cell->material_id(),
                                                  reference_area) :
                    0.;
                const double trace_dc =
                  raw_trace_area > area_floor ?
                    compute_wave_speed_derivative(trace_area,
                                                  other->material_id(),
                                                  reference_area) :
                    0.;
                const auto derivative =
                  [&](double da, double du, double dat, double dut) {
                    const double dc = .5 * (cell_dc * da + trace_dc * dat);
                    // F=M*ydot-R: negate the derivative of the raw HLL flux.
                    return -.5 * bn * (p_cell - p_other) / density *
                           (.5 * bn * (du + dut) / c - mean_u * dc / (c * c));
                  };
                std::vector<types::global_dof_index> indices(
                  cell->get_fe().n_dofs_per_cell());
                cell->get_dof_indices(indices);
                for (unsigned int j = 0; j < indices.size(); ++j)
                  {
                    const double entry = derivative(fev[area].value(j, 0),
                                                    fev[velocity].value(j, 0),
                                                    0.,
                                                    0.);
                    if (entry != 0.)
                      destination.add(face.trace.u_hat_dof, indices[j], entry);
                  }
                destination.add(face.trace.u_hat_dof,
                                face.trace.a_hat_dof,
                                derivative(0., 0., 1., 0.));
                destination.add(face.trace.u_hat_dof,
                                face.trace.u_hat_dof,
                                derivative(0., 0., 0., 1.));
              }
          }
      }
    else if (numerical_flux_type == NumericalFluxType::LAX_FRIEDRICHS ||
             numerical_flux_type == NumericalFluxType::HLL_HDG)
      {
        // Their prescribed-pressure fluxes have no state-dependent weights.
      }
    destination.compress(VectorOperation::add);
  }

  // ============================================================================
  // assemble_jacobian
  //
  // J_IDA = dF/dy + alpha * dF/dydot = -dR/dy + alpha * M.
  //
  // The blocks are added first and compressed once; only then is the matrix
  // scaled and the mass term added, because *= and the ghost exchange of add()
  // both need the matrix in a compressed state.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_jacobian(const double      t,
                                                    const VectorType &y,
                                                    const VectorType &ydot,
                                                    const double      alpha)
  {
    TimerOutput::Scope timer(computing_timer, "assemble_jacobian");
    if (verbosity > 1)
      deallog.push("assemble_jacobian");
    deallog << "t=" << t << std::endl;

    assemble_state_jacobian(t, y, ydot);
    assemble_derivative_jacobian(t, y, ydot);

    // State assembly already leaves the state Jacobian in this matrix.
    jacobian_matrix.add(alpha, *derivative_jacobian_matrix_);
    if (!jacobian_export_filename.empty() && !jacobian_exported &&
        t >= jacobian_export_time)
      {
        export_jacobian_matrix_market(jacobian_export_filename, t, alpha);
        jacobian_exported = true;
      }
    if (verbosity > 1)
      deallog.pop();
  }

  template <int dim, int spacedim>
  std::vector<
    std::vector<std::pair<types::global_dof_index, types::global_dof_index>>>
  BloodFlowSystem<dim, spacedim>::junction_trace_dofs() const
  {
    std::vector<
      std::vector<std::pair<types::global_dof_index, types::global_dof_index>>>
                                         result;
    std::vector<types::global_dof_index> dofs;
    for (const auto &J : junctions)
      {
        auto &branches = result.emplace_back();
        for (const auto &hf : J.half_faces)
          {
            dofs.resize(hf.cell->get_fe().n_dofs_per_cell());
            hf.cell->get_dof_indices(dofs);
            branches.push_back(face_trace_dofs(dofs, hf.face_no));
          }
      }
    return result;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_jacobian_into(
    const double         t,
    const VectorType    &y,
    const VectorType    &ydot,
    const double         alpha,
    LocalJacobianTarget &target)
  {
    TimerOutput::Scope timer(computing_timer, "assemble_jacobian");
    AssertThrow(!external_pressure_provider,
                ExcMessage("assemble_jacobian_into() does not support an "
                           "external pressure provider."));
    // Same sequence as assemble_state_jacobian() and assemble_jacobian():
    // J = -(blocks + invariant part + state continuity rows) + alpha * D.
    update_ghosted_vectors(y);
    assemble_derivative_jacobian(t, y, ydot);
    jacobian_sink_.route_to(&target);
    try
      {
        target.set_entry_factor(-1.0);
        assemble_jacobian_cell_block(t, y_relevant);
        assemble_jacobian_trace_interior_block(y_relevant);
        assemble_jacobian_trace_boundary_block(t, y_relevant, false);
        assemble_jacobian_trace_junction_block(y_relevant, false);
        assemble_jacobian_trace_continuity_block();
        assemble_jacobian_rcr_capacitor_block(y_relevant, false);
        jacobian_sink_.add(1., invariant_state_jacobian_matrix_);
        target.set_entry_factor(alpha);
        jacobian_sink_.add(1., *derivative_jacobian_matrix_);
        target.set_entry_factor(1.0);
      }
    catch (...)
      {
        jacobian_sink_.route_to(nullptr);
        throw;
      }
    jacobian_sink_.route_to(nullptr);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::export_jacobian_matrix_market(
    const std::string &filename,
    const double       t,
    const double       alpha) const
  {
    types::global_dof_index local_nnz = 0;
    {
      std::ofstream part(filename + ".part" +
                         Utilities::int_to_string(this_mpi_process, 4));
      part << std::setprecision(17) << std::scientific;
      for (const auto row : locally_owned_dofs_)
        for (auto it = jacobian_matrix.begin(row);
             it != jacobian_matrix.end(row);
             ++it)
          {
            // Matrix Market is 1-based
            part << row + 1 << ' ' << it->column() + 1 << ' ' << it->value()
                 << '\n';
            ++local_nnz;
          }
    }

    const types::global_dof_index nnz =
      Utilities::MPI::sum(local_nnz, mpi_communicator_);

    if (this_mpi_process == 0)
      {
        std::ofstream header(filename + ".header");
        header << "%%MatrixMarket matrix coordinate real general\n"
               << "% IDA Jacobian J = -dR/dy + alpha*M, t = " << t
               << ", alpha = " << alpha << ", MPI ranks = " << n_mpi_processes
               << '\n'
               << jacobian_matrix.m() << ' ' << jacobian_matrix.n() << ' '
               << nnz << '\n';
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_state_jacobian(
    const double      t,
    const VectorType &y,
    const VectorType &ydot)
  {
    (void)ydot;
    update_ghosted_vectors(y);
    jacobian_matrix = 0.0;
    assemble_jacobian_cell_block(t, y_relevant);
    assemble_jacobian_trace_interior_block(y_relevant);
    assemble_jacobian_trace_boundary_block(t, y_relevant, false);
    assemble_jacobian_trace_junction_block(y_relevant, false);
    if (interior_transmission == InteriorTransmission::flux)
      assemble_jacobian_trace_continuity_block();
    assemble_jacobian_rcr_capacitor_block(y_relevant, false);
    jacobian_matrix.compress(VectorOperation::add);
    jacobian_matrix.add(1., invariant_state_jacobian_matrix_);
    if (interior_transmission == InteriorTransmission::state)
      assemble_jacobian_trace_continuity_block();
    jacobian_matrix *= -1.0;
    jacobian_matrix.compress(VectorOperation::insert);
    if (external_pressure_provider)
      add_external_pressure_state_jacobian(t,
                                           y,
                                           external_pressure_provider,
                                           jacobian_matrix);
    if (state_jacobian_matrix_has_retained_owners())
      {
        auto next = std::make_shared<MatrixType>();
        next->reinit(jacobian_matrix);
        state_jacobian_matrix_ = std::move(next);
      }
    state_jacobian_matrix_->copy_from(jacobian_matrix);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_derivative_jacobian(
    const double      t,
    const VectorType &y,
    const VectorType &ydot)
  {
    (void)t;
    (void)y;
    (void)ydot;
    // Only the mesh mass matrices and terminal capacitances enter this block.
    // They change during setup or parameter reload, which invalidate the cache.
    if (derivative_jacobian_is_current_)
      return;
    // Retained immutable consumers keep the previous version alive. Rebuild
    // into a new owner before changing its values.
    if (derivative_jacobian_matrix_has_retained_owners())
      {
        auto next = std::make_shared<MatrixType>();
        next->reinit(*derivative_jacobian_matrix_);
        derivative_jacobian_matrix_ = std::move(next);
      }
    *derivative_jacobian_matrix_ = 0.0;

    derivative_jacobian_matrix_->add(1., cell_mass_matrix_);

    for (const auto &[bid, pc_dof] : rcr_pc_dof)
      if (locally_owned_dofs_.is_element(pc_dof))
        derivative_jacobian_matrix_->add(pc_dof, pc_dof, rcr_map.at(bid).C);

    derivative_jacobian_matrix_->compress(VectorOperation::add);
    derivative_jacobian_is_current_ = true;
  }

  template <int dim, int spacedim>
  const MatrixType &
  BloodFlowSystem<dim, spacedim>::state_jacobian_matrix() const
  {
    return *state_jacobian_matrix_;
  }

  template <int dim, int spacedim>
  std::shared_ptr<const MatrixType>
  BloodFlowSystem<dim, spacedim>::state_jacobian_matrix_owner() const
  {
    return state_jacobian_matrix_;
  }

  template <int dim, int spacedim>
  const MatrixType &
  BloodFlowSystem<dim, spacedim>::derivative_jacobian_matrix() const
  {
    return *derivative_jacobian_matrix_;
  }

  template <int dim, int spacedim>
  std::shared_ptr<const MatrixType>
  BloodFlowSystem<dim, spacedim>::derivative_jacobian_matrix_owner() const
  {
    return derivative_jacobian_matrix_;
  }

  template <int dim, int spacedim>
  bool
  BloodFlowSystem<dim, spacedim>::derivative_jacobian_is_state_independent()
    const
  {
    return true;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_jacobian_cell_block(
    const double t,
    const VectorType & /*y*/)
  {
    TimerOutput::Scope timer(computing_timer, "assemble_jacobian_cell_block");


    const FEValuesExtractors::Scalar area_extractor(0);
    const FEValuesExtractors::Scalar velocity_extractor(1);
    const FEValuesExtractors::Scalar a_hat_extractor(2); // trace area
    const FEValuesExtractors::Scalar u_hat_extractor(3); // trace velocity

    const QGauss<dim>     quad_cell(std::max(fe_degree, 1u) + 1);
    const QGauss<dim - 1> quad_face(std::max(fe_degree, 1u) + 1);

    hp::FEValues<dim, spacedim>     hp_fev(fe_collection_,
                                       hp::QCollection<dim>(quad_cell),
                                       update_values | update_gradients |
                                         update_quadrature_points |
                                         update_JxW_values);
    hp::FEFaceValues<dim, spacedim> hp_fef(fe_collection_,
                                           hp::QCollection<dim - 1>(quad_face),
                                           update_values | update_JxW_values |
                                             update_normal_vectors);

    const double rho = density;
    (void)t;
    const unsigned int  max_dofs = fe_collection_.max_dofs_per_cell();
    std::vector<double> local_values(max_dofs);
    std::vector<types::global_dof_index> ldofs(max_dofs);
    std::vector<double>    A_h(quad_cell.size()), U_h(quad_cell.size());
    std::vector<double>    Ah_q(quad_face.size()), Uh_q(quad_face.size());
    std::vector<double>    Ahat_q(quad_face.size()), Uhat_q(quad_face.size());
    FullMatrix<double>     cell_matrix(max_dofs, max_dofs);
    constexpr unsigned int n_trace_columns =
      2 * GeometryInfo<dim>::faces_per_cell;
    std::array<types::global_dof_index, n_trace_columns> trace_columns;
    boost::container::small_vector<double, 64>           trace_values;
    trace_values.resize(max_dofs * n_trace_columns);

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;
        const unsigned int n_dofs = cell->get_fe().n_dofs_per_cell();
        local_values.resize(n_dofs);
        cell_matrix.reinit(n_dofs, n_dofs);
        trace_values.resize(n_dofs * n_trace_columns);

        const unsigned int vid = cell->material_id();

        const double eta = 2.0 * (friction_profile + 2.0) * numbers::PI *
                           vessel_map.at(vid).dynamic_viscosity / rho;

        hp_fev.reinit(cell);
        const auto &fev = hp_fev.get_present_fe_values();

        const auto &JxW = fev.get_JxW_values();
        ldofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs);
        local_values.resize(ldofs.size());
        y_relevant.extract_subvector_to(ldofs, local_values);

        fev[area_extractor].get_function_values_from_local_dof_values(
          local_values, A_h);
        fev[velocity_extractor].get_function_values_from_local_dof_values(
          local_values, U_h);

        cell_matrix = 0.0;
        std::fill(trace_values.begin(), trace_values.end(), 0.0);

        // ---- Block (1,1) volume - cell_matrix
        // -------------------------------
        for (unsigned int q = 0; q < quad_cell.size(); ++q)
          {
            const double A    = std::max(A_h[q], minimum_positive_area_);
            const double U    = U_h[q];
            const double dpdA = compute_pressure_derivative(
              A, vid, compute_a_d_at_point(cell, fev.quadrature_point(q)));
            const double c2_A = A / rho * dpdA;

            for (unsigned int i = 0; i < n_dofs; ++i)
              {
                const unsigned int ci =
                  cell->get_fe().system_to_component_index(i).first;
                if (ci >= 2)
                  continue;
                const Tensor<1, spacedim> grad_phiA =
                  fev[area_extractor].gradient(i, q);
                const Tensor<1, spacedim> grad_phiU =
                  fev[velocity_extractor].gradient(i, q);
                const double phi_U = fev[velocity_extractor].value(i, q);
                const Tensor<1, spacedim> b = compute_directional_vector(cell);

                for (unsigned int j = 0; j < n_dofs; ++j)
                  {
                    if (cell->get_fe().system_to_component_index(j).first >= 2)
                      continue;
                    const double trial_A = fev[area_extractor].value(j, q);
                    const double trial_U = fev[velocity_extractor].value(j, q);

                    double contrib = 0.0;
                    if (ci == 0)
                      contrib = (U * trial_A + A * trial_U) * (b * grad_phiA);
                    else
                      contrib =
                        (c2_A / A * trial_A + U * trial_U) * (b * grad_phiU) -
                        eta * (trial_U / A - U * trial_A / (A * A)) * phi_U;

                    cell_matrix(i, j) += contrib * JxW[q];
                  }
              }
          }

        // ---- Block (1,1) face + Block (1,2)
        // --------------------------------- Face cell-cell ->
        // cell_matrix

        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            hp_fef.reinit(cell, f);
            const auto  &fef     = hp_fef.get_present_fe_values();
            const auto  &normals = fef.get_normal_vectors();
            const auto  &JxW_f   = fef.get_JxW_values();
            const double ad_face = compute_a_d_at_face(cell, f);
            fef[area_extractor].get_function_values_from_local_dof_values(
              local_values, Ah_q);
            fef[velocity_extractor].get_function_values_from_local_dof_values(
              local_values, Uh_q);

            // This cell's OWN trace values / DOFs on face f — must
            // match the extractor read in assemble_cell_residuals,
            // otherwise the analytic Jacobian differentiates w.r.t.
            // the wrong column.
            fef[a_hat_extractor].get_function_values_from_local_dof_values(
              local_values, Ahat_q);
            fef[u_hat_extractor].get_function_values_from_local_dof_values(
              local_values, Uhat_q);
            const double A_hat = std::max(Ahat_q[0], minimum_positive_area_);
            const double U_hat = Uhat_q[0];

            const auto [loc_a_hat_dof, loc_u_hat_dof] =
              face_trace_dofs(ldofs, f);
            const FaceTraceDof td{loc_a_hat_dof, loc_u_hat_dof};
            trace_columns[2 * f]     = td.a_hat_dof;
            trace_columns[2 * f + 1] = td.u_hat_dof;

            for (unsigned int q = 0; q < quad_face.size(); ++q)
              {
                const double A_in = std::max(Ah_q[q], minimum_positive_area_);
                const double U_in = Uh_q[q];
                const double bn =
                  compute_tangent_normal_product(cell, normals[q]);

                // (1,1) face -> cell_matrix
                for (unsigned int j = 0; j < n_dofs; ++j)
                  {
                    const double dA = fef[area_extractor].value(j, q);
                    const double dU = fef[velocity_extractor].value(j, q);
                    if (dA == 0.0 && dU == 0.0)
                      continue;

                    const auto [dFA, dFU] = numerical_flux_jac(bn,
                                                               bn,
                                                               A_in,
                                                               U_in,
                                                               A_hat,
                                                               U_hat,
                                                               dA,
                                                               dU,
                                                               0.0,
                                                               0.0,
                                                               vid,
                                                               vid,
                                                               ad_face,
                                                               ad_face);

                    for (unsigned int i = 0; i < n_dofs; ++i)
                      {
                        const unsigned int comp =
                          cell->get_fe().system_to_component_index(i).first;
                        if (comp >= 2)
                          continue; // trace rows carry no cell flux
                        const double phi = fef.shape_value(i, q);
                        cell_matrix(i, j) -=
                          (comp == 0 ? dFA : dFU) * phi * JxW_f[q];
                      }
                  }

                // (1,2) -> trace_values (trace cols)
                for (const auto trace_col : {td.a_hat_dof, td.u_hat_dof})
                  {
                    const bool         is_a = (trace_col == td.a_hat_dof);
                    const unsigned int local_trace_column =
                      2 * f + (is_a ? 0 : 1);
                    const double dA_hat = is_a ? 1.0 : 0.0;
                    const double dU_hat = is_a ? 0.0 : 1.0;

                    const auto [dFA, dFU] = numerical_flux_jac(bn,
                                                               bn,
                                                               A_in,
                                                               U_in,
                                                               A_hat,
                                                               U_hat,
                                                               0.0,
                                                               0.0,
                                                               dA_hat,
                                                               dU_hat,
                                                               vid,
                                                               vid,
                                                               ad_face,
                                                               ad_face);

                    for (unsigned int i = 0; i < n_dofs; ++i)
                      {
                        const unsigned int comp =
                          cell->get_fe().system_to_component_index(i).first;
                        if (comp >= 2)
                          continue; // trace rows carry no cell flux
                        const double phi = fef.shape_value(i, q);
                        trace_values[i * n_trace_columns + local_trace_column] =
                          -(comp == 0 ? dFA : dFU) * phi * JxW_f[q];
                      }
                  }
              }
          }
        // Scatter trace columns before volume + face cell-cell entries.
        for (unsigned int i = 0; i < n_dofs; ++i)
          {
            const double *row_values =
              trace_values.data() + i * n_trace_columns;
            if (std::any_of(row_values,
                            row_values + n_trace_columns,
                            [](const double value) { return value != 0.0; }))
              jacobian_sink_.add(ldofs[i],
                                 n_trace_columns,
                                 trace_columns.data(),
                                 row_values,
                                 true,
                                 false);
          }
        jacobian_sink_.add(ldofs, cell_matrix);
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_jacobian_trace_interior_block(
    const VectorType &y)
  {
    TimerOutput::Scope timer(computing_timer,
                             "assemble_jacobian_trace_interior_block");


    if (interior_transmission == InteriorTransmission::flux)
      {
        const FEValuesExtractors::Scalar area(0), velocity(1), trace_area(2),
          trace_velocity(3);
        const QGauss<dim - 1>           quadrature(1);
        hp::FEFaceValues<dim, spacedim> values(
          fe_collection_,
          hp::QCollection<dim - 1>(quadrature),
          update_values | update_normal_vectors);
        std::vector<types::global_dof_index> indices;
        for (const auto &face : interior_faces)
          for (unsigned int side = 0; side < 2; ++side)
            {
              const auto &cell = side == 0 ? face.cell : face.neighbor;
              const auto  f = side == 0 ? face.face_no : face.neighbor_face_no;
              const auto &trace =
                side == 0 ? face.cell_trace : face.neighbor_trace;
              values.reinit(cell, f);
              const auto         &fev = values.get_present_fe_values();
              std::vector<double> a(1), u(1);
              fev[area].get_function_values(y, a);
              fev[velocity].get_function_values(y, u);
              const double bn =
                compute_tangent_normal_product(cell, fev.normal_vector(0));
              const double ad = compute_a_d_at_face(cell, f);
              indices.resize(cell->get_fe().n_dofs_per_cell());
              cell->get_dof_indices(indices);
              for (unsigned int j = 0; j < indices.size(); ++j)
                {
                  const auto flux = numerical_flux_jac(
                    bn,
                    bn,
                    std::max(a[0], minimum_positive_area_),
                    u[0],
                    std::max(static_cast<double>(y[trace.a_hat_dof]),
                             minimum_positive_area_),
                    y[trace.u_hat_dof],
                    fev[area].value(j, 0),
                    fev[velocity].value(j, 0),
                    fev[trace_area].value(j, 0),
                    fev[trace_velocity].value(j, 0),
                    cell->material_id(),
                    cell->material_id(),
                    ad,
                    ad);
                  jacobian_sink_.add(face.trace.a_hat_dof, indices[j], flux[0]);
                  jacobian_sink_.add(face.trace.u_hat_dof, indices[j], flux[1]);
                }
            }
        return;
      }

    // FEValues and FEFaceValues read through the ghosted state vector. It
    // is sized dof_handler_.n_dofs(), which get_function_values() asserts, and
    // it holds every entry a locally owned cell can ask for, including the ones
    // on its ghost neighbours.
    const VectorType &y_cell = y_relevant;

    const FEValuesExtractors::Scalar area_extractor(0);
    const FEValuesExtractors::Scalar velocity_extractor(1);

    const QGauss<dim - 1>           quad_face(1);
    hp::FEFaceValues<dim, spacedim> hp_fef(fe_collection_,
                                           hp::QCollection<dim - 1>(quad_face),
                                           update_values |
                                             update_normal_vectors);

    for (const auto &face : interior_faces)
      {
        const auto        &cell  = face.cell;
        const auto        &nb    = face.neighbor;
        const unsigned int f     = face.face_no;
        const unsigned int nb_f  = face.neighbor_face_no;
        const unsigned int vid_L = cell->material_id();
        const unsigned int vid_R = nb->material_id();
        // A non-junction interior face joins two cells of the same vessel
        // at one point, so both states and the trace share its a_d.
        const double ad_face = compute_a_d_at_face(cell, f);
        const double ad_L    = ad_face;
        const double ad_R    = ad_face;
        // ---- Left cell: state and normal
        // --------------------------------
        hp_fef.reinit(cell, f);
        const double bn_L = compute_interior_tangent_normal_product(
          cell, hp_fef.get_present_fe_values().get_normal_vectors()[0]);

        std::vector<double> A_Lv(1), U_Lv(1);
        hp_fef.get_present_fe_values()[area_extractor].get_function_values(
          y_cell, A_Lv);
        hp_fef.get_present_fe_values()[velocity_extractor].get_function_values(
          y_cell, U_Lv);
        const double A_L = std::max(A_Lv[0], minimum_positive_area_);
        const double U_L = U_Lv[0];

        std::vector<types::global_dof_index> ldofs_L(
          fe_collection_.max_dofs_per_cell());
        ldofs_L.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs_L);

        // ---- Right cell: state and normal
        // --------------------------------
        hp_fef.reinit(nb, nb_f);
        const double bn_R = compute_interior_tangent_normal_product(
          nb, hp_fef.get_present_fe_values().get_normal_vectors()[0]);

        std::vector<double> A_Rv(1), U_Rv(1);
        hp_fef.get_present_fe_values()[area_extractor].get_function_values(
          y_cell, A_Rv);
        hp_fef.get_present_fe_values()[velocity_extractor].get_function_values(
          y_cell, U_Rv);
        const double A_R = std::max(A_Rv[0], minimum_positive_area_);
        const double U_R = U_Rv[0];

        std::vector<types::global_dof_index> ldofs_R(
          fe_collection_.max_dofs_per_cell());
        ldofs_R.resize(nb->get_fe().n_dofs_per_cell());
        nb->get_dof_indices(ldofs_R);

        // ---- Trace state
        // -------------------------------------------------
        double A_hat_cur = 0.0, U_hat_cur = 0.0;
        A_hat_cur          = y(face.trace.a_hat_dof);
        U_hat_cur          = y(face.trace.u_hat_dof);
        const double A_hat = std::max(A_hat_cur, minimum_positive_area_);
        const double U_hat = U_hat_cur;

        const FaceTraceDof           &td    = face.trace;
        const types::global_dof_index a_row = td.a_hat_dof;
        const types::global_dof_index u_row = td.u_hat_dof;

        // ================================================================
        // Block (trace, cell_L): dR/dw_L
        // Linearise F_hat(bn_L,bn_L, A_L,U_L, A_hat,U_hat)
        // w.r.t. w_L. Interior = L (trial nonzero), exterior =
        // trace (trial zero).
        // ================================================================
        hp_fef.reinit(cell, f);
        for (unsigned int j = 0; j < cell->get_fe().n_dofs_per_cell(); ++j)
          {
            const double phi_A =
              hp_fef.get_present_fe_values()[area_extractor].value(j, 0);
            const double phi_U =
              hp_fef.get_present_fe_values()[velocity_extractor].value(j, 0);

            const auto [dFA, dFU] =
              numerical_flux_jac(bn_L,
                                 bn_L,
                                 A_L,
                                 U_L,
                                 A_hat,
                                 U_hat,
                                 phi_A,
                                 phi_U, // trial on interior (L)
                                 0.0,
                                 0.0, // trace DOF fixed here
                                 vid_L,
                                 vid_R,
                                 ad_L,
                                 ad_face);

            jacobian_sink_.add(a_row, ldofs_L[j], dFA);
            jacobian_sink_.add(u_row, ldofs_L[j], dFU);
          }

        // ================================================================
        // Block (trace, cell_R): dR/dw_R
        // Linearise F_hat(bn_R,bn_R, A_R,U_R, A_hat,U_hat)
        // w.r.t. w_R. Interior = R (trial nonzero), exterior =
        // trace (trial zero).
        // ================================================================
        hp_fef.reinit(nb, nb_f);
        for (unsigned int j = 0; j < nb->get_fe().n_dofs_per_cell(); ++j)
          {
            const double phi_A =
              hp_fef.get_present_fe_values()[area_extractor].value(j, 0);
            const double phi_U =
              hp_fef.get_present_fe_values()[velocity_extractor].value(j, 0);

            const auto [dFA, dFU] =
              numerical_flux_jac(bn_R,
                                 bn_R,
                                 A_R,
                                 U_R,
                                 A_hat,
                                 U_hat,
                                 phi_A,
                                 phi_U, // trial on interior (R)
                                 0.0,
                                 0.0, // trace DOF fixed here
                                 vid_R,
                                 vid_L,
                                 ad_R,
                                 ad_face);

            jacobian_sink_.add(a_row, ldofs_R[j], dFA);
            jacobian_sink_.add(u_row, ldofs_R[j], dFU);
          }

        // ================================================================
        // Block (trace, trace): dR/d(A_hat, U_hat)
        // Trace appears as the EXTERIOR state in both fluxes.
        // Contribution from left flux: trial on exterior =
        // (dA_hat, dU_hat). Contribution from right flux: same
        // trial. Sum both contributions.
        // ================================================================
        // Unit perturbations in A_hat and U_hat:
        for (const auto &[dA_hat_trial, dU_hat_trial, col] :
             {std::tuple{1.0, 0.0, td.a_hat_dof},
              std::tuple{0.0, 1.0, td.u_hat_dof}})
          {
            // Left flux: exterior trial = (dA_hat_trial,
            // dU_hat_trial)
            const auto [dFA_L, dFU_L] =
              numerical_flux_jac(bn_L,
                                 bn_L,
                                 A_L,
                                 U_L,
                                 A_hat,
                                 U_hat,
                                 0.0,
                                 0.0, // interior trial = 0
                                 dA_hat_trial,
                                 dU_hat_trial,
                                 vid_L,
                                 vid_R,
                                 ad_L,
                                 ad_face);

            // Right flux: exterior trial = (dA_hat_trial,
            // dU_hat_trial)
            const auto [dFA_R, dFU_R] =
              numerical_flux_jac(bn_R,
                                 bn_R,
                                 A_R,
                                 U_R,
                                 A_hat,
                                 U_hat,
                                 0.0,
                                 0.0, // interior trial = 0
                                 dA_hat_trial,
                                 dU_hat_trial,
                                 vid_R,
                                 vid_L,
                                 ad_R,
                                 ad_face);

            jacobian_sink_.add(a_row, col, dFA_L + dFA_R);
            jacobian_sink_.add(u_row, col, dFU_L + dFU_R);
          }
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_jacobian_trace_boundary_block(
    const double      t,
    const VectorType &y,
    const bool        include_invariant_terms)
  {
    TimerOutput::Scope timer(computing_timer,
                             "assemble_jacobian_trace_boundary_block");


    const FEValuesExtractors::Scalar area_extractor(0);
    const FEValuesExtractors::Scalar velocity_extractor(1);

    std::vector<types::global_dof_index> ldofs(
      fe_collection_.max_dofs_per_cell());
    std::vector<double> local_values(fe_collection_.max_dofs_per_cell());
    std::vector<double> A_int_v(1);

    const QGauss<dim - 1>           quad_face(1);
    hp::FEFaceValues<dim, spacedim> hp_fef(fe_collection_,
                                           hp::QCollection<dim - 1>(quad_face),
                                           update_values);

    (void)t;

    for (const auto &face : boundary_faces)
      {
        const auto        &cell = face.cell;
        const unsigned int f    = face.face_no;

        const types::boundary_id bid = cell->face(f)->boundary_id();
        const unsigned int       vid = cell->material_id();
        // const auto              &vpp = vessel_map.at(vid);

        hp_fef.reinit(cell, f);
        const auto &fef = hp_fef.get_present_fe_values();
        ldofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs);
        local_values.resize(ldofs.size());
        y_relevant.extract_subvector_to(ldofs, local_values);
        fef[area_extractor].get_function_values_from_local_dof_values(
          local_values, A_int_v);

        const double A_int     = std::max(A_int_v[0], minimum_positive_area_);
        const double a_d_local = compute_a_d_at_face(cell, f);
        const double dc_int =
          0.25 * compute_invariant_derivative(A_int, vid, a_d_local);

        const double A_hat_cur = y(face.a_hat_dof);
        const double A_hat     = std::max(A_hat_cur, minimum_positive_area_);
        const double dc_hat =
          0.25 * compute_invariant_derivative(A_hat, vid, a_d_local);
        const double dPdA_hat =
          compute_pressure_derivative(A_hat, vid, a_d_local);

        const types::global_dof_index a_row = face.a_hat_dof;
        const types::global_dof_index u_row = face.u_hat_dof;

        const auto add_area_flux_jacobian = [&](const double coefficient) {
          jacobian_sink_.add(a_row,
                             a_row,
                             coefficient * numerical_area_flux_derivative(
                                             cell, f, y, 0., 0., 1., 0.));
          jacobian_sink_.add(a_row,
                             u_row,
                             coefficient * numerical_area_flux_derivative(
                                             cell, f, y, 0., 0., 0., 1.));
          for (unsigned int j = 0; j < cell->get_fe().n_dofs_per_cell(); ++j)
            {
              const double dA = fef[area_extractor].value(j, 0);
              const double dU = fef[velocity_extractor].value(j, 0);
              const double derivative =
                numerical_area_flux_derivative(cell, f, y, dA, dU, 0., 0.);
              jacobian_sink_.add(a_row, ldofs[j], coefficient * derivative);
            }
        };

        if (outlet_type == "Dirichlet")
          {
            if (include_invariant_terms)
              {
                jacobian_sink_.add(a_row, a_row, 1.0);
                jacobian_sink_.add(u_row, u_row, 1.0);
              }
          }
        else if (bid == 0) // inflow
          {
            // R1 = conservative numerical area flux + Q_in(t)
            // R2 = U_hat - 4(c_hat - c0) - W2_int
            // where W2_int = U_int - 4(c_int - c0)

            add_area_flux_jacobian(1.0);

            // \partialR2/\partialA_hat,
            // \partialR2/\partialU_hat
            jacobian_sink_.add(u_row, a_row, -4.0 * dc_hat);
            if (include_invariant_terms)
              jacobian_sink_.add(u_row, u_row, 1.0);

            // \partialR2/\partial(A_int, U_int) — block (2,1)
            for (unsigned int j = 0; j < cell->get_fe().n_dofs_per_cell(); ++j)
              {
                const double phi_A = fef[area_extractor].value(j, 0);
                const double phi_U = include_invariant_terms ?
                                       fef[velocity_extractor].value(j, 0) :
                                       0.;
                // \partialW2_int/\partialw_int = phi_U -
                // 4*dc_int*phi_A
                jacobian_sink_.add(u_row,
                                   ldofs[j],
                                   -(phi_U - 4.0 * dc_int * phi_A));
              }
          }
        else if (sealed_terminal_ids.count(bid))
          {
            const double sign = f == 1 ? 1. : -1.;
            add_area_flux_jacobian(1.0);
            jacobian_sink_.add(u_row, a_row, sign * 4. * dc_hat);
            if (include_invariant_terms)
              jacobian_sink_.add(u_row, u_row, 1.);
            for (unsigned int j = 0; j < cell->get_fe().n_dofs_per_cell(); ++j)
              {
                const double phi_U = include_invariant_terms ?
                                       fef[velocity_extractor].value(j, 0) :
                                       0.;
                jacobian_sink_.add(u_row,
                                   ldofs[j],
                                   -phi_U - sign * 4. * dc_int *
                                              fef[area_extractor].value(j, 0));
              }
          }
        else if (terminal_links.count(bid))
          {
            const double sign       = terminal_ports.at(bid).outward_sign;
            double       resistance = rcr_map.at(bid).R1;
            if (!rcr_pc_dof.count(bid))
              {
                double conductance = 0.;
                for (const auto &[other, edge_resistance] :
                     terminal_links.at(bid))
                  conductance += 1. / edge_resistance;
                resistance = 1. / conductance;
                for (const auto &[other, edge_resistance] :
                     terminal_links.at(bid))
                  if (rcr_pc_dof.count(other))
                    {
                      if (include_invariant_terms)
                        jacobian_sink_.add(a_row,
                                           terminal_pressure_dof(other),
                                           -resistance / edge_resistance);
                    }
                  else
                    jacobian_sink_.add(a_row,
                                       terminal_pressure_dof(other),
                                       -resistance / edge_resistance *
                                         terminal_pressure_derivative(other,
                                                                      y));
              }
            jacobian_sink_.add(a_row, a_row, dPdA_hat);
            add_area_flux_jacobian(-resistance);
            jacobian_sink_.add(u_row, a_row, sign * 4. * dc_hat);
            if (include_invariant_terms)
              jacobian_sink_.add(u_row, u_row, 1.);
            for (unsigned int j = 0; j < cell->get_fe().n_dofs_per_cell(); ++j)
              {
                const double phi_U = include_invariant_terms ?
                                       fef[velocity_extractor].value(j, 0) :
                                       0.;
                jacobian_sink_.add(u_row,
                                   ldofs[j],
                                   -phi_U - sign * 4. * dc_int *
                                              fef[area_extractor].value(j, 0));
              }
          }
        else if (outlet_type == "RCR" && rcr_map.count(bid) &&
                 (rcr_map.at(bid).R1 > 0.0 || rcr_map.at(bid).R2 > 0.0))

          {
            const auto  &rcr        = rcr_map.at(bid);
            const double sign       = f == 1 ? 1. : -1.;
            const double resistance = rcr.C > 0. ? rcr.R1 : rcr.R1 + rcr.R2;
            jacobian_sink_.add(a_row, a_row, dPdA_hat);
            add_area_flux_jacobian(-resistance);
            jacobian_sink_.add(u_row, a_row, sign * 4. * dc_hat);
            if (include_invariant_terms)
              jacobian_sink_.add(u_row, u_row, 1.);
            for (unsigned int j = 0; j < cell->get_fe().n_dofs_per_cell(); ++j)
              {
                const double phi_A = fef[area_extractor].value(j, 0);
                const double phi_U = include_invariant_terms ?
                                       fef[velocity_extractor].value(j, 0) :
                                       0.;
                jacobian_sink_.add(u_row,
                                   ldofs[j],
                                   -(phi_U + sign * 4. * dc_int * phi_A));
              }
          }
        else // Reflection
          {
            const double Rt = reflection_coefficient;

            // R1 = U_hat + 4(c_hat - c0) - W1_int
            // R2 = U_hat - 4(c_hat - c0) - (-Rt * W1_int)

            // \partialR1/\partialA_hat,
            // \partialR1/\partialU_hat
            jacobian_sink_.add(a_row, a_row, 4.0 * dc_hat);
            if (include_invariant_terms)
              jacobian_sink_.add(a_row, u_row, 1.0);

            // \partialR2/\partialA_hat,
            // \partialR2/\partialU_hat
            jacobian_sink_.add(u_row, a_row, -4.0 * dc_hat);
            if (include_invariant_terms)
              jacobian_sink_.add(u_row, u_row, 1.0);

            // \partialR1 and \partialR2 /\partial(A_int,U_int)
            // via W1_int
            for (unsigned int j = 0; j < cell->get_fe().n_dofs_per_cell(); ++j)
              {
                const double phi_A = fef[area_extractor].value(j, 0);
                const double phi_U = include_invariant_terms ?
                                       fef[velocity_extractor].value(j, 0) :
                                       0.;
                const double dW1   = phi_U + 4.0 * dc_int * phi_A;
                jacobian_sink_.add(a_row, ldofs[j], -dW1);
                jacobian_sink_.add(u_row, ldofs[j], Rt * dW1);
              }
          }
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_jacobian_rcr_capacitor_block(
    const VectorType &y,
    const bool        include_invariant_terms)
  {
    if (rcr_pc_dof.empty())
      return;

    for (const auto &face : boundary_faces)
      {
        const auto        &cell = face.cell;
        const unsigned int f    = face.face_no;
        const auto         pit  = rcr_pc_dof.find(cell->face(f)->boundary_id());
        if (pit == rcr_pc_dof.end())
          continue;

        const types::global_dof_index pc_dof = pit->second;
        const auto &rcr = rcr_map.at(cell->face(f)->boundary_id());

        // The capacitor residual is C*Pc_dot - Q_out + discharge.
        const auto bid = cell->face(f)->boundary_id();
        jacobian_sink_.add(
          pc_dof,
          face.a_hat_dof,
          numerical_area_flux_derivative(cell, f, y, 0., 0., 1., 0.));
        jacobian_sink_.add(
          pc_dof,
          face.u_hat_dof,
          numerical_area_flux_derivative(cell, f, y, 0., 0., 0., 1.));
        Point<dim> unit_point;
        unit_point[0] = static_cast<double>(f);
        std::vector<types::global_dof_index> cell_dofs(
          cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(cell_dofs);
        for (unsigned int j = 0; j < cell_dofs.size(); ++j)
          {
            const double dA =
              cell->get_fe().shape_value_component(j, unit_point, 0);
            const double dU =
              cell->get_fe().shape_value_component(j, unit_point, 1);
            jacobian_sink_.add(
              pc_dof,
              cell_dofs[j],
              numerical_area_flux_derivative(cell, f, y, dA, dU, 0., 0.));
          }
        if (terminal_links.count(bid))
          {
            double conductance = 0.;
            for (const auto &[other, resistance] : terminal_links.at(bid))
              {
                if (include_invariant_terms)
                  conductance += 1. / resistance;
                if (rcr_pc_dof.count(other))
                  {
                    if (include_invariant_terms)
                      jacobian_sink_.add(pc_dof,
                                         terminal_pressure_dof(other),
                                         1. / resistance);
                  }
                else
                  jacobian_sink_.add(pc_dof,
                                     terminal_pressure_dof(other),
                                     terminal_pressure_derivative(other, y) /
                                       resistance);
              }
            if (include_invariant_terms)
              jacobian_sink_.add(pc_dof, pc_dof, -conductance);
          }
        else if (include_invariant_terms)
          jacobian_sink_.add(pc_dof, pc_dof, -1.0 / rcr.R2);

        // res_A = P(Â) - R1*Q - Pc  ->  d(res_A)/dPc = -1
        if (include_invariant_terms)
          jacobian_sink_.add(face.a_hat_dof, pc_dof, -1.0);
      }
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::assemble_jacobian_trace_junction_block(
    const VectorType &y,
    const bool        include_invariant_terms)
  {
    TimerOutput::Scope timer(computing_timer,
                             "assemble_jacobian_trace_junction_block");

    if (junctions.empty())
      return;


    const FEValuesExtractors::Scalar area_extractor(0);
    const FEValuesExtractors::Scalar velocity_extractor(1);

    const QGauss<dim - 1>           quad_face(1);
    hp::FEFaceValues<dim, spacedim> hp_fef(fe_collection_,
                                           hp::QCollection<dim - 1>(quad_face),
                                           update_values);

    const double rho   = density;
    const double A_min = minimum_positive_area_;

    std::vector<double> local_values(fe_collection_.max_dofs_per_cell());
    std::vector<double> Av(1);
    std::vector<double> A_int, A_hat, U_hat, dP_hat, dc_hat_v, dc_int_v;
    std::vector<int>    orient;
    std::vector<types::global_dof_index>              a_row, u_row;
    std::vector<std::vector<types::global_dof_index>> cell_dofs;

    for (const auto &J : junctions)
      {
        const unsigned int K = J.n_vessels();

        A_int.resize(K);
        A_hat.resize(K);
        U_hat.resize(K);
        dP_hat.resize(K);
        dc_hat_v.resize(K);
        dc_int_v.resize(K);
        orient.resize(K);
        a_row.resize(K);
        u_row.resize(K);
        cell_dofs.resize(K);

        for (unsigned int i = 0; i < K; ++i)
          {
            const auto        &hf  = J.half_faces[i];
            const unsigned int vid = hf.cell->material_id();

            cell_dofs[i].resize(hf.cell->get_fe().n_dofs_per_cell());
            hf.cell->get_dof_indices(cell_dofs[i]);
            local_values.resize(cell_dofs[i].size());
            y_relevant.extract_subvector_to(cell_dofs[i], local_values);
            hp_fef.reinit(hf.cell, hf.face_no);
            const auto &fef = hp_fef.get_present_fe_values();
            fef[area_extractor].get_function_values_from_local_dof_values(
              local_values, Av);

            A_int[i]  = std::max(Av[0], A_min);
            orient[i] = hf.orientation;

            const double a_d_face = compute_a_d_at_face(hf.cell, hf.face_no);
            dc_int_v[i] =
              0.25 * compute_invariant_derivative(A_int[i], vid, a_d_face);


            // c0[i]       =
            // compute_wave_speed(vessel_map.at(vid).a_d, vid);
            // dc_int_v[i] = compute_wave_speed_derivative(A_int[i],
            // vid);

            // const auto  key = canonical_face_key(hf.cell, hf.face_no);
            // const auto &td  = face_dof_map.at(key);
            // a_row[i]        = td.a_hat_dof;
            // u_row[i]        = td.u_hat_dof;

            // A_hat[i] = std::max(y(a_row[i]), A_min);
            // U_hat[i] = y(u_row[i]);

            const auto [a_hat_dof, u_hat_dof] =
              face_trace_dofs(cell_dofs[i], hf.face_no);

            a_row[i] = a_hat_dof;
            u_row[i] = u_hat_dof;

            A_hat[i] = std::max(y(a_row[i]), A_min);
            U_hat[i] = y(u_row[i]);

            dc_hat_v[i] =
              0.25 * compute_invariant_derivative(A_hat[i], vid, a_d_face);
            dP_hat[i] = compute_pressure_derivative(A_hat[i], vid, a_d_face);
          }

        // Row a_row[0]: sum of the outward numerical area fluxes is zero.
        // This is the same flux used by each incident cell's face residual.
        if (locally_owned_dofs_.is_element(a_row[0]))
          for (unsigned int i = 0; i < K; ++i)
            {
              const auto &hf = J.half_faces[i];
              jacobian_sink_.add(a_row[0],
                                 a_row[i],
                                 numerical_area_flux_derivative(
                                   hf.cell, hf.face_no, y, 0., 0., 1., 0.));
              jacobian_sink_.add(a_row[0],
                                 u_row[i],
                                 numerical_area_flux_derivative(
                                   hf.cell, hf.face_no, y, 0., 0., 0., 1.));

              hp_fef.reinit(hf.cell, hf.face_no);
              const auto &fef = hp_fef.get_present_fe_values();
              for (unsigned int j = 0; j < hf.cell->get_fe().n_dofs_per_cell();
                   ++j)
                {
                  const double dA = fef[area_extractor].value(j, 0);
                  const double dU = fef[velocity_extractor].value(j, 0);
                  jacobian_sink_.add(a_row[0],
                                     cell_dofs[i][j],
                                     numerical_area_flux_derivative(
                                       hf.cell, hf.face_no, y, dA, dU, 0., 0.));
                }
            }

        // Rows u_row[0..K-2]: H_0 − H_i = 0
        for (unsigned int i = 1; i < K; ++i)
          {
            if (!locally_owned_dofs_.is_element(u_row[i - 1]))
              continue;

            // \partialH_0/\partialA_hat_0 ,
            // \partialH_0/\partialU_hat_0
            jacobian_sink_.add(u_row[i - 1], a_row[0], dP_hat[0] / rho);
            jacobian_sink_.add(u_row[i - 1], u_row[0], gamma * U_hat[0]);
            //  \partial(-H_i)/\partialA_hat_i,
            //  \partial(-H_i)/\partialU_hat_i
            jacobian_sink_.add(u_row[i - 1], a_row[i], -dP_hat[i] / rho);
            jacobian_sink_.add(u_row[i - 1], u_row[i], -gamma * U_hat[i]);
          }

        // Compat row for vessel 0 -> u_row[K-1]
        // Compat row for vessel i>=1 -> a_row[i]
        for (unsigned int i = 0; i < K; ++i)
          {
            const double                  s = static_cast<double>(orient[i]);
            const types::global_dof_index rr =
              (i == 0) ? u_row[K - 1] : a_row[i];

            if (!locally_owned_dofs_.is_element(rr))
              continue;

            // \partial/\partialA_hat_i, \partial/\partialU_hat_i of
            // (U_hat_i + s*4(c_hat_i - c0_i) - W_i)
            jacobian_sink_.add(rr, a_row[i], s * 4.0 * dc_hat_v[i]);
            if (include_invariant_terms)
              jacobian_sink_.add(rr, u_row[i], 1.0);

            // \partial(-W_i)/\partial(A_int_i, U_int_i)
            const unsigned int vid = J.half_faces[i].cell->material_id();
            hp_fef.reinit(J.half_faces[i].cell, J.half_faces[i].face_no);
            const auto &fef = hp_fef.get_present_fe_values();

            for (unsigned int j = 0;
                 j < J.half_faces[i].cell->get_fe().n_dofs_per_cell();
                 ++j)
              {
                const double phi_A = fef[area_extractor].value(j, 0);
                const double phi_U = include_invariant_terms ?
                                       fef[velocity_extractor].value(j, 0) :
                                       0.;
                // \partialW_i/\partialw = phi_U +
                // s*4*dc_int_v[i]*phi_A
                const double dW = phi_U + s * 4.0 * dc_int_v[i] * phi_A;
                jacobian_sink_.add(rr, cell_dofs[i][j], -dW);
              }
            (void)vid;
          }
      }
  }

  // ============================================================================
  // compute_pressure
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::compute_pressure(const VectorType &y,
                                                   VectorType       &p) const
  {
    compute_pressure(y, p, time);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::compute_pressure(const VectorType &y,
                                                   VectorType       &p,
                                                   const double      t) const
  {
    compute_pressure_impl(y, p, t, nullptr);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::compute_pressure(
    const VectorType               &y,
    VectorType                     &p,
    const double                    t,
    const ExternalPressureProvider &provider) const
  {
    AssertThrow(provider,
                ExcMessage("An external-pressure provider cannot be empty."));
    compute_pressure_impl(y, p, t, &provider);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::compute_pressure(const VectorType &y,
                                                   const VectorType &ydot,
                                                   VectorType       &p,
                                                   const double      t) const
  {
    compute_pressure_impl(y, p, t, nullptr);
    (void)ydot;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::compute_pressure_impl(
    const VectorType               &y,
    VectorType                     &p,
    const double                    t,
    const ExternalPressureProvider *provider) const
  {
    TimerOutput::Scope timer(computing_timer, "compute_pressure");

    p = 0.0;

    std::vector<types::global_dof_index> ldofs(
      fe_collection_.max_dofs_per_cell());

    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;

        ldofs.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(ldofs);

        for (unsigned int i = 0; i < cell->get_fe().n_dofs_per_cell(); ++i)
          if (cell->get_fe().system_to_component_index(i).first == 0)
            {
              const auto   point = support_point(cell, i);
              const double A     = y(ldofs[i]);
              const double base_pressure =
                compute_pressure_value(A,
                                       cell->material_id(),
                                       compute_a_d_at_point(cell, point));
              p(ldofs[i]) =
                base_pressure +
                external_pressure({t, point, cell->material_id(), cell->id()},
                                  provider);
            }
      }

    p.compress(VectorOperation::insert);
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::pressure(const double       area,
                                           const unsigned int vessel_id) const
  {
    return compute_pressure_value(area, vessel_id);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::set_external_pressure_provider(
    ExternalPressureProvider provider)
  {
    external_pressure_provider = std::move(provider);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::clear_external_pressure_provider()
  {
    external_pressure_provider = {};
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::external_pressure(
    const PressureEvaluationPoint &evaluation) const
  {
    if (!external_pressure_provider)
      return 0.0;
    return external_pressure_provider(evaluation);
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::pressure(const double           area,
                                           const unsigned int     vessel_id,
                                           const double           t,
                                           const Point<spacedim> &point) const
  {
    return compute_physical_pressure(
      area, vessel_id, vessel_map.at(vessel_id).a_d, t, point);
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::pressure_derivative(
    const double       area,
    const unsigned int vessel_id) const
  {
    return compute_pressure_derivative(area, vessel_id);
  }

  template <int dim, int spacedim>
  double
  BloodFlowSystem<dim, spacedim>::wave_speed(const double       area,
                                             const unsigned int vessel_id) const
  {
    return compute_wave_speed(area, vessel_id);
  }

  template <int dim, int spacedim>
  const typename BloodFlowSystem<dim, spacedim>::VesselProperties &
  BloodFlowSystem<dim, spacedim>::vessel_properties(
    const unsigned int vessel_id) const
  {
    return vessel_map.at(vessel_id);
  }


  // ============================================================================
  // output_results
  //
  // DataOut needs a ghosted vector over the FE range: it evaluates on every
  // locally owned cell, whose DoFs are all owned, but the ghosted form is what
  // the interface expects and it costs one exchange per field.  Each rank
  // writes its own .vtu and rank 0 records the .pvtu/.pvd, which is the
  // standard deal.II parallel output path -- no gathering to one rank.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::output_results(const VectorType &y,
                                                 const VectorType &pressure_vec,
                                                 const unsigned int cycle) const
  {
    TimerOutput::Scope timer(computing_timer, "output_results");

    const std::string dir =
      output_directory + (output_directory.empty() ? "" : "/");

    auto to_fe_ghosted = [this](const VectorType &src) {
      VectorType ghosted(locally_owned_dofs_,
                         locally_relevant_dofs_,
                         mpi_communicator_);
      ghosted = src;
      return ghosted;
    };

    const VectorType sol_fe = to_fe_ghosted(y);
    const VectorType p_fe   = to_fe_ghosted(pressure_vec);

    DataOut<dim, spacedim> data_out;
    data_out.attach_dof_handler(dof_handler_);

    std::vector<DataComponentInterpretation::DataComponentInterpretation>
      interp(5, DataComponentInterpretation::component_is_scalar);

    std::vector<std::string> names = {
      "area", "velocity", "A_hat", "U_hat", "Pc"};
    data_out.add_data_vector(sol_fe,
                             names,
                             DataOut<dim, spacedim>::type_dof_data,
                             interp);

    names = {"pressure", "unused", "unused_p2", "unused_p3", "unused_p4"};
    data_out.add_data_vector(p_fe,
                             names,
                             DataOut<dim, spacedim>::type_dof_data,
                             interp);

    // Which rank owns which cell, so the partition is visible in the output.
    Vector<double> subdomain(triangulation_.n_active_cells());
    for (unsigned int i = 0; i < subdomain.size(); ++i)
      subdomain(i) = triangulation_.locally_owned_subdomain();
    data_out.add_data_vector(subdomain, "subdomain");
    Vector<double> vessel_ids(triangulation_.n_active_cells());
    for (const auto &cell : triangulation_.active_cell_iterators())
      if (cell->is_locally_owned())
        vessel_ids(cell->active_cell_index()) = cell->material_id();
    data_out.add_data_vector(vessel_ids, "vessel_id");

    data_out.build_patches();

    // Writes <name>-<cycle>.<rank>.vtu on each rank plus the .pvtu record, and
    // appends the time step to the .pvd on rank 0.
    static std::vector<std::pair<double, std::string>> pvd_records;
    const std::string pvtu = data_out.write_vtu_with_pvtu_record(
      dir, output_filename, cycle, mpi_communicator_, 5);

    if (this_mpi_process == 0)
      {
        pvd_records.emplace_back(time, pvtu);
        std::ofstream pvd(dir + output_filename + ".pvd");
        DataOutBase::write_pvd_record(pvd, pvd_records);
        pcout << "  Wrote <" << pvtu << ">" << std::endl;
      }
  }

  // ============================================================================
  // compute_errors
  //
  // integrate_difference() fills one entry per locally owned cell and
  // compute_global_error() does the reduction across ranks, so the printed
  // numbers are the global ones.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::compute_errors(const unsigned int k)
  {
    TimerOutput::Scope timer(computing_timer, "compute_errors");

    // Four-component manufactured solutions predate the terminal field.
    // Extend them by zero in Pc, which is excluded by both error masks.
    if (exact_solution.n_components != 4 && exact_solution.n_components != 5)
      {
        pcout << "Skipping error computation: exact solution has "
              << exact_solution.n_components << " components, expected 4 or 5."
              << std::endl;
        return;
      }
    // The masks select the physical fields from the five-component element.
    // Meaningful only for manufactured-solution verification runs.
    const ComponentSelectFunction<spacedim> area_mask(0, 1.0, 5);
    const ComponentSelectFunction<spacedim> vel_mask(1, 1.0, 5);

    Vector<float> diff(triangulation_.n_active_cells());

    VectorType cell_sol_ghosted(locally_owned_dofs_,
                                locally_relevant_dofs_,
                                mpi_communicator_);
    cell_sol_ghosted = solution;
    exact_solution.set_time(time);
    std::vector<std::function<double(const Point<spacedim> &)>> values;
    std::vector<std::function<Tensor<1, spacedim>(const Point<spacedim> &)>>
      gradients;
    for (unsigned int c = 0; c < 5; ++c)
      {
        values.emplace_back([this, c](const Point<spacedim> &point) {
          return c < exact_solution.n_components ?
                   exact_solution.value(point, c) :
                   0.;
        });
        gradients.emplace_back([this, c](const Point<spacedim> &point) {
          return c < exact_solution.n_components ?
                   exact_solution.gradient(point, c) :
                   Tensor<1, spacedim>();
        });
      }
    const FunctionFromFunctionObjects<spacedim> exact(values, gradients);

    auto l2_error = [&](const ComponentSelectFunction<spacedim> &mask) {
      VectorTools::integrate_difference(dof_handler_,
                                        cell_sol_ghosted,
                                        exact,
                                        diff,
                                        QGauss<dim>(fe_degree + 3),
                                        VectorTools::L2_norm,
                                        &mask);
      return VectorTools::compute_global_error(triangulation_,
                                               diff,
                                               VectorTools::L2_norm);
    };
    auto h1_error = [&](const ComponentSelectFunction<spacedim> &mask) {
      VectorTools::integrate_difference(dof_handler_,
                                        cell_sol_ghosted,
                                        exact,
                                        diff,
                                        QGauss<dim>(fe_degree + 3),
                                        VectorTools::H1_seminorm,
                                        &mask);
      return VectorTools::compute_global_error(triangulation_,
                                               diff,
                                               VectorTools::H1_seminorm);
    };

    const double AL2 = l2_error(area_mask);
    const double AH1 = h1_error(area_mask);
    const double UL2 = l2_error(vel_mask);
    const double UH1 = h1_error(vel_mask);

    static double prev_AL2 = 0, prev_AH1 = 0, prev_UL2 = 0, prev_UH1 = 0;

    auto rate = [&](double prev, double cur) -> double {
      return (k == 0 || prev == 0.0) ? 0.0 :
                                       std::log(prev / cur) / std::log(2.0);
    };

    pcout << std::scientific << std::setprecision(3) << "=== Errors t=" << time
          << " cycle " << k + 1 << " ===\n"
          << " A  L2=" << AL2 << " rate=" << rate(prev_AL2, AL2) << "\n"
          << " A  H1=" << AH1 << " rate=" << rate(prev_AH1, AH1) << "\n"
          << " U  L2=" << UL2 << " rate=" << rate(prev_UL2, UL2) << "\n"
          << " U  H1=" << UH1 << " rate=" << rate(prev_UH1, UH1) << "\n"
          << " DoFs cell="
          << Utilities::MPI::sum<types::global_dof_index>(
               cell_dofs_owned.n_elements(), mpi_communicator_)
          << " trace="
          << Utilities::MPI::sum<types::global_dof_index>(
               trace_dofs_owned.n_elements(), mpi_communicator_)
          << " total=" << n_total_dofs << "\n"
          << std::string(60, '=') << "\n";

    prev_AL2 = AL2;
    prev_AH1 = AH1;
    prev_UL2 = UL2;
    prev_UH1 = UH1;
  }

  // ============================================================================
  // check_mass_conservation  ->  mass_conservation.csv
  //
  // Compares dV/dt (the integrated IDA area derivative when available, or a
  // finite difference between consecutive outputs otherwise) with the net
  // flux through the inlet and terminals.  The reductions are collective;
  // only rank 0 writes.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::check_mass_conservation(
    const VectorType &y,
    const double      t,
    const VectorType *ydot) const
  {
    TimerOutput::Scope timer(computing_timer, "check_mass_conservation");

    // This routine is collective, so every rank must either provide the IDA
    // derivative or use the output-to-output fallback.
    const unsigned int derivative_ranks =
      Utilities::MPI::sum(ydot != nullptr ? 1u : 0u, mpi_communicator_);
    const unsigned int n_ranks =
      Utilities::MPI::n_mpi_processes(mpi_communicator_);
    AssertThrow(derivative_ranks == 0 || derivative_ranks == n_ranks,
                ExcMessage("All MPI ranks must pass the same ydot state."));

    const FEValuesExtractors::Scalar area_extr(0);
    const QGauss<dim>                quad(fe_degree + 2);
    hp::FEValues<dim, spacedim>      hp_fev(fe_collection_,
                                       hp::QCollection<dim>(quad),
                                       update_values | update_JxW_values);

    std::vector<double> A_q(quad.size());
    double              ida_dVdt = 0.0;
    if (derivative_ranks != 0)
      {
        // Reuse the existing ghosted vector sequentially; do not retain a
        // second full locally relevant state just for this diagnostic.
        update_ghosted_vectors(*ydot);
        double local_dVdt = 0.0;
        for (const auto &cell : dof_handler_.active_cell_iterators())
          {
            if (!cell->is_locally_owned())
              continue;
            hp_fev.reinit(cell);
            const auto &fev = hp_fev.get_present_fe_values();
            fev[area_extr].get_function_values(y_relevant, A_q);
            for (unsigned int q = 0; q < quad.size(); ++q)
              local_dVdt += A_q[q] * fev.JxW(q);
          }
        ida_dVdt = Utilities::MPI::sum(local_dVdt, mpi_communicator_);
      }

    // Force y_relevant to reflect *this* y, not whatever trial iterate IDA
    // last evaluated a residual/Jacobian at.  Without this, the volume
    // integral below can read a stale snapshot, producing exact-zero dV/dt on
    // some steps and an overshooting "catch-up" jump on the next.
    update_ghosted_vectors(y);

    double local_volume = 0.0;
    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;
        hp_fev.reinit(cell);
        const auto &fev = hp_fev.get_present_fe_values();
        fev[area_extr].get_function_values(y_relevant, A_q);
        for (unsigned int q = 0; q < quad.size(); ++q)
          local_volume += A_q[q] * fev.JxW(q);
      }
    const double total_volume =
      Utilities::MPI::sum(local_volume, mpi_communicator_);

    double local_net_flux = 0.0;
    for (const auto &cell : dof_handler_.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;
        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
          {
            if (!cell->face(f)->at_boundary())
              continue;
            if (is_junction_face(cell->id(), f))
              continue;

            local_net_flux -= numerical_area_flux(cell, f, y_relevant);
          }
      }
    const double net_flux =
      Utilities::MPI::sum(local_net_flux, mpi_communicator_);

    if (!mass_initialized)
      {
        mass_prev_volume = total_volume;
        mass_prev_t      = t;
        mass_initialized = true;
      }

    const double dt = t - mass_prev_t;
    const double dVdt =
      derivative_ranks != 0 ?
        ida_dVdt :
        ((dt > 0.0) ? (total_volume - mass_prev_volume) / dt : 0.0);
    const double imbalance = dVdt - net_flux;

    // Normalise against a slowly varying flow scale (running peak |net_flux|),
    // not the instantaneous value: net_flux crosses zero every cardiac cycle,
    // and dividing by it there would blow the ratio up for a tiny imbalance.
    mass_flow_scale = std::max(mass_flow_scale, std::abs(net_flux));
    const double rel_imbalance =
      std::abs(imbalance) / std::max(1e-12, mass_flow_scale);

    if (mass_log.is_open())
      write_table_row(
        mass_log, t, total_volume, dVdt, net_flux, imbalance, rel_imbalance);

    // Two independent gates: relative-to-peak-flow AND an absolute floor, so
    // a genuine problem cannot hide behind either one.
    constexpr double rel_imbalance_warn_tol = 0.20;
    constexpr double abs_imbalance_warn_tol = 1e-5;
    if (rel_imbalance > rel_imbalance_warn_tol &&
        std::abs(imbalance) > abs_imbalance_warn_tol)
      pcout << "  [mass check WARNING] t=" << t << " dV/dt=" << dVdt
            << " net_flux=" << net_flux << " imbalance=" << imbalance << " ("
            << rel_imbalance * 100.0 << "% of peak flow)" << std::endl;

    mass_prev_volume = total_volume;
    mass_prev_t      = t;
  }

  // ============================================================================
  // open_output_files
  //
  // Opens the per-vessel probes and mass_conservation.csv, and resets the
  // running state of the mass check and of the BDF-order histogram.  Call once
  // per simulation (per refinement cycle), before ida.solve_dae().
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::open_output_files()
  {
    open_csv_files();

    mass_initialized = false;
    mass_prev_volume = 0.0;
    mass_prev_t      = 0.0;
    mass_flow_scale  = 0.0;

    collective_table_action(mpi_communicator_, [&]() {
      mass_log.close();
      if (this_mpi_process == 0 && !output_mass_conservation_csv_file.empty())
        {
          mass_log.open(prepare_table_path(output_directory,
                                           output_mass_conservation_csv_file),
                        {{"t", ColumnType::real},
                         {"total_volume", ColumnType::real},
                         {"dVdt", ColumnType::real},
                         {"net_flux", ColumnType::real},
                         {"imbalance", ColumnType::real},
                         {"rel_imbalance", ColumnType::real}});
        }
    });

    bdf_steps.fill(0);
    bdf_prev_nst             = 0;
    ida_jacobian_evaluations = ida_linear_solves = ida_linear_iterations = 0;
    accepted_h_min                 = std::numeric_limits<double>::infinity();
    accepted_h_max                 = 0.;
    accepted_step_extrema_complete = true;
    previous_console_statistics    = IDAOutputRecord{};
    statistics_header_written      = false;
    statistics_start               = std::chrono::steady_clock::now();

    ida_history.clear();
    prev_nni  = 0;
    prev_ncfn = 0;
    prev_netf = 0;
    prev_nre  = 0;
    prev_nls  = 0;

    collective_table_action(mpi_communicator_, [&]() {
      ida_history_log.close();
      if (this_mpi_process == 0 && !output_ida_step_history_csv_file.empty())
        {
          ida_history_log.open(
            prepare_table_path(output_directory,
                               output_ida_step_history_csv_file),
            {{"output_time", ColumnType::real},
             {"ida_time", ColumnType::real},
             {"steps_interval", ColumnType::integer},
             {"steps_cumulative", ColumnType::integer},
             {"nonlin_iters_interval", ColumnType::integer},
             {"nonlin_iters_cumulative", ColumnType::integer},
             {"nonlin_iters_per_step", ColumnType::real},
             {"nonlin_fails_interval", ColumnType::integer},
             {"err_test_fails_interval", ColumnType::integer},
             {"residual_evals_interval", ColumnType::integer},
             {"lin_setups_interval", ColumnType::integer},
             {"last_step_size", ColumnType::real},
             {"last_order", ColumnType::integer},
             {"nonlin_fails_cumulative", ColumnType::integer},
             {"err_test_fails_cumulative", ColumnType::integer},
             {"residual_evals_cumulative", ColumnType::integer},
             {"lin_setups_cumulative", ColumnType::integer},
             {"jacobian_evals_cumulative", ColumnType::integer},
             {"linear_solves_cumulative", ColumnType::integer},
             {"linear_iters_cumulative", ColumnType::integer},
             {"min_step_size", ColumnType::real},
             {"max_step_size", ColumnType::real},
             {"step_extrema_available", ColumnType::integer}});
        }
    });

    is_prev_nst = is_prev_nni = is_prev_ncfn = is_prev_netf = is_prev_nls = 0;
    is_t_accepted = ida_parameters.initial_time;

    collective_table_action(mpi_communicator_, [&]() {
      ida_internal_log.close();
      if (this_mpi_process == 0 && !output_ida_internal_steps_csv_file.empty())
        {
          ida_internal_log.open(
            prepare_table_path(output_directory,
                               output_ida_internal_steps_csv_file),
            {{"step", ColumnType::integer},
             {"t", ColumnType::real},
             {"h", ColumnType::real},
             {"order", ColumnType::integer},
             {"nonlin_iters", ColumnType::integer},
             {"nonlin_iters_cumulative", ColumnType::integer},
             {"nonlin_conv_fails", ColumnType::integer},
             {"err_test_fails", ColumnType::integer},
             {"jacobian_setups", ColumnType::integer}});
        }
    });
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::poll_ida_internal_step(
    const SUNDIALS::IDA<VectorType> &ida,
    const bool                       resync_time,
    const bool                       require_consecutive_steps)
  {
    void *mem = internal_ida_access::get_ida_mem(ida);
    if (mem == nullptr)
      return;

    long int nst = 0;
    IDAGetNumSteps(mem, &nst);
    if (nst == is_prev_nst)
      {
        if (resync_time)
          AssertThrow(IDAGetCurrentTime(mem, &is_t_accepted) == 0,
                      ExcMessage("Cannot resynchronize accepted IDA time."));
        return; // no new accepted step
      }
    if (nst != is_prev_nst + 1)
      {
        AssertThrow(
          !require_consecutive_steps,
          ExcMessage(
            "Accepted-step observation gap: poll IDA from every residual and output callback."));
        accepted_step_extrema_complete = false;
      }

    long int nni = 0, ncfn = 0, netf = 0, nls = 0;
    int      klast = 0;
    double   hlast = 0.0;
    IDAGetNumNonlinSolvIters(mem, &nni);
    IDAGetNumNonlinSolvConvFails(mem, &ncfn);
    IDAGetNumErrTestFails(mem, &netf);
    IDAGetNumLinSolvSetups(mem, &nls);
    IDAGetLastOrder(mem, &klast);
    IDAGetLastStep(mem, &hlast);
    const double accepted_h = std::abs(hlast);
    AssertThrow(std::isfinite(accepted_h) && accepted_h > 0.,
                ExcInternalError());
    accepted_h_min = std::min(accepted_h_min, accepted_h);
    accepted_h_max = std::max(accepted_h_max, accepted_h);
    if (klast >= 1 && klast <= 5)
      bdf_steps[klast] += nst - std::max(is_prev_nst, bdf_prev_nst);

    // Inside the residual, IDA's tn is the *trial* time, so accumulate t += h.
    // In output_step / after solve_dae, tn is exact -> resync.
    is_t_accepted += hlast * static_cast<double>(nst - is_prev_nst);
    if (resync_time)
      IDAGetCurrentTime(mem, &is_t_accepted);

    if (this_mpi_process == 0 && ida_internal_log.is_open())
      {
        if (ida_internal_log.is_hdf5())
          write_table_row(ida_internal_log,
                          nst,
                          is_t_accepted,
                          hlast,
                          klast,
                          nni - is_prev_nni,
                          nni,
                          ncfn - is_prev_ncfn,
                          netf - is_prev_netf,
                          nls - is_prev_nls);
        else
          ida_internal_log.csv_stream()
            << nst << ',' << std::scientific << std::setprecision(12)
            << is_t_accepted << ',' << std::setprecision(6) << hlast << ','
            << klast << ',' << (nni - is_prev_nni) << ',' << nni << ','
            << (ncfn - is_prev_ncfn) << ',' << (netf - is_prev_netf) << ','
            << (nls - is_prev_nls) << '\n';
      }

    is_prev_nst  = nst;
    is_prev_nni  = nni;
    is_prev_ncfn = ncfn;
    is_prev_netf = netf;
    is_prev_nls  = nls;
  }

  // ============================================================================
  // write_output_step
  //
  // One row in every HDG_IDA_Vessel_<vid>.csv owned by this rank and one row
  // in mass_conservation.csv.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::write_output_step(const double      t,
                                                    const VectorType &sol,
                                                    const VectorType *ydot)
  {
    write_csv_row(t, sol, ydot);
    check_mass_conservation(sol, t, ydot);
  }

  // ============================================================================
  // record_ida_step
  //
  // Called at the top of output_step, i.e. once per output time requested
  // through the output period.  deal.II's solve_dae() lets IDA take as many
  // internal (adaptive) steps as it needs to pass the requested time, then
  // interpolates the solution back to it.  The difference of IDA's cumulative
  // counters between two consecutive calls is therefore exactly the work IDA
  // did to get from the previous output time to this one:
  //
  //   steps_interval        : internal BDF steps accepted in the interval
  //   nonlin_iters_interval : Newton iterations over all of those steps
  //                           (including iterations of rejected attempts)
  //
  // The record is kept in ida_history and streamed to ida_step_history.csv.
  // Per-residual polling attributes the runner's BDF histogram to each
  // accepted step. Output-only library clients retain grouped attribution to
  // the last accepted order; either path counts each step once.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::record_ida_step(
    const SUNDIALS::IDA<VectorType> &ida)
  {
    void *mem = internal_ida_access::get_ida_mem(ida);
    if (mem == nullptr)
      return;
    double t = 0.0;
    IDAGetCurrentTime(mem, &t);
    record_ida_step(ida, t);
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::record_ida_step(
    const SUNDIALS::IDA<VectorType> &ida,
    const double                     t)
  {
    void *mem = internal_ida_access::get_ida_mem(ida);
    if (mem == nullptr)
      return;

    IDAOutputRecord rec = current_ida_statistics(ida, t);
    const auto nst = rec.steps_cumulative, nni = rec.nonlin_iters_cumulative,
               ncfn            = rec.nonlin_fails_cumulative,
               netf            = rec.err_test_fails_cumulative,
               nre             = rec.residual_evals_cumulative,
               nls             = rec.lin_setups_cumulative;
    const long int delta_steps = nst - bdf_prev_nst;
    // Preserve grouped output-only histories for library clients that do not
    // poll each residual; the runner already attributed every accepted step.
    if (nst > is_prev_nst && rec.last_order >= 1 && rec.last_order <= 5)
      bdf_steps[rec.last_order] += nst - std::max(is_prev_nst, bdf_prev_nst);
    bdf_prev_nst = nst;

    // ---- per-output-time record ---------------------------------------------

    rec.steps_interval          = delta_steps;
    rec.steps_cumulative        = nst;
    rec.nonlin_iters_interval   = nni - prev_nni;
    rec.nonlin_iters_cumulative = nni;
    rec.nonlin_fails_interval   = ncfn - prev_ncfn;
    rec.err_test_fails_interval = netf - prev_netf;
    rec.residual_evals_interval = nre - prev_nre;
    rec.lin_setups_interval     = nls - prev_nls;
    ida_history.push_back(rec);

    prev_nni  = nni;
    prev_ncfn = ncfn;
    prev_netf = netf;
    prev_nre  = nre;
    prev_nls  = nls;

    if (ida_history_log.is_open())
      {
        const double iters_per_step =
          rec.steps_interval > 0 ?
            static_cast<double>(rec.nonlin_iters_interval) /
              static_cast<double>(rec.steps_interval) :
            0.0;

        if (ida_history_log.is_hdf5())
          write_table_row(ida_history_log,
                          rec.output_time,
                          rec.ida_time,
                          rec.steps_interval,
                          rec.steps_cumulative,
                          rec.nonlin_iters_interval,
                          rec.nonlin_iters_cumulative,
                          iters_per_step,
                          rec.nonlin_fails_interval,
                          rec.err_test_fails_interval,
                          rec.residual_evals_interval,
                          rec.lin_setups_interval,
                          rec.last_step_size,
                          rec.last_order,
                          rec.nonlin_fails_cumulative,
                          rec.err_test_fails_cumulative,
                          rec.residual_evals_cumulative,
                          rec.lin_setups_cumulative,
                          rec.jacobian_evals_cumulative,
                          rec.linear_solves_cumulative,
                          rec.linear_iters_cumulative,
                          rec.minimum_step_size,
                          rec.maximum_step_size,
                          rec.step_extrema_available);
        else
          {
            ida_history_log.csv_stream()
              << std::scientific << std::setprecision(10) << rec.output_time
              << ',' << rec.ida_time << ',' << rec.steps_interval << ','
              << rec.steps_cumulative << ',' << rec.nonlin_iters_interval << ','
              << rec.nonlin_iters_cumulative << ',' << std::setprecision(4)
              << iters_per_step << ',' << rec.nonlin_fails_interval << ','
              << rec.err_test_fails_interval << ','
              << rec.residual_evals_interval << ',' << rec.lin_setups_interval
              << ',' << std::setprecision(6) << rec.last_step_size << ','
              << rec.last_order << ',' << rec.nonlin_fails_cumulative << ','
              << rec.err_test_fails_cumulative << ','
              << rec.residual_evals_cumulative << ','
              << rec.lin_setups_cumulative << ','
              << rec.jacobian_evals_cumulative << ','
              << rec.linear_solves_cumulative << ','
              << rec.linear_iters_cumulative << ',' << rec.minimum_step_size
              << ',' << rec.maximum_step_size << ','
              << rec.step_extrema_available << '\n';
            ida_history_log.flush();
          }
      }
  }

  template <int dim, int spacedim>
  typename BloodFlowSystem<dim, spacedim>::IDAOutputRecord
  BloodFlowSystem<dim, spacedim>::current_ida_statistics(
    const SUNDIALS::IDA<VectorType> &ida,
    const double                     output_time) const
  {
    void *memory = internal_ida_access::get_ida_mem(ida);
    AssertThrow(memory != nullptr,
                ExcMessage("IDA statistics requested before setup."));
    IDAOutputRecord record;
    record.output_time = output_time;
    AssertThrow(
      IDAGetNumSteps(memory, &record.steps_cumulative) == 0 &&
        IDAGetNumNonlinSolvIters(memory, &record.nonlin_iters_cumulative) ==
          0 &&
        IDAGetNumNonlinSolvConvFails(memory, &record.nonlin_fails_cumulative) ==
          0 &&
        IDAGetNumErrTestFails(memory, &record.err_test_fails_cumulative) == 0 &&
        IDAGetNumResEvals(memory, &record.residual_evals_cumulative) == 0 &&
        IDAGetNumLinSolvSetups(memory, &record.lin_setups_cumulative) == 0 &&
        IDAGetCurrentTime(memory, &record.ida_time) == 0,
      ExcMessage("Cannot read native IDA statistics."));
    if (record.steps_cumulative > 0)
      {
        AssertThrow(IDAGetLastStep(memory, &record.last_step_size) == 0 &&
                      IDAGetLastOrder(memory, &record.last_order) == 0,
                    ExcInternalError());
        record.step_extrema_available = accepted_step_extrema_complete &&
                                        is_prev_nst == record.steps_cumulative;
        if (record.step_extrema_available)
          {
            record.minimum_step_size = accepted_h_min;
            record.maximum_step_size = accepted_h_max;
          }
      }
    record.jacobian_evals_cumulative = ida_jacobian_evaluations;
    record.linear_solves_cumulative  = ida_linear_solves;
    record.linear_iters_cumulative   = ida_linear_iterations;
    return record;
  }

  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::print_current_statistics(
    const SUNDIALS::IDA<VectorType> &ida,
    const double                     output_time)
  {
    if (!print_statistics || this_mpi_process != 0)
      return;
    const auto  current  = current_ida_statistics(ida, output_time);
    const auto &previous = previous_console_statistics;
    const auto  counts   = [](const long int now, const long int before) {
      return std::to_string(now - before) + "/" + std::to_string(now);
    };
    const auto step = [&](const double value) {
      if (current.steps_cumulative == 0 || value == 0.)
        return std::string("-");
      std::ostringstream text;
      text << std::scientific << std::setprecision(3) << value;
      return text.str();
    };
    std::ostringstream table;
    if (!statistics_header_written)
      {
        table
          << "IDA current statistics: d/t = since previous output / cumulative; h extrema = accepted steps\n"
          << "|        t_output |           t_IDA |     h_last |      h_min |      h_max | q |   steps d/t |  Newton d/t |       J d/t |       R d/t |      LS d/t |  Krylov d/t |     err d/t |   Nfail d/t |     wall_s |\n";
        statistics_header_written = true;
      }
    table << std::scientific << std::setprecision(9) << "| " << std::setw(15)
          << current.output_time << " | " << std::setw(15) << current.ida_time
          << " | " << std::setw(10) << step(current.last_step_size) << " | "
          << std::setw(10) << step(current.minimum_step_size) << " | "
          << std::setw(10) << step(current.maximum_step_size) << " | "
          << std::setw(1) << current.last_order;
    for (const auto &value :
         {counts(current.steps_cumulative, previous.steps_cumulative),
          counts(current.nonlin_iters_cumulative,
                 previous.nonlin_iters_cumulative),
          counts(current.jacobian_evals_cumulative,
                 previous.jacobian_evals_cumulative),
          counts(current.residual_evals_cumulative,
                 previous.residual_evals_cumulative),
          counts(current.linear_solves_cumulative,
                 previous.linear_solves_cumulative),
          counts(current.linear_iters_cumulative,
                 previous.linear_iters_cumulative),
          counts(current.err_test_fails_cumulative,
                 previous.err_test_fails_cumulative),
          counts(current.nonlin_fails_cumulative,
                 previous.nonlin_fails_cumulative)})
      table << " | " << std::setw(11) << value;
    table << std::setprecision(3) << " | " << std::setw(10)
          << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           statistics_start)
               .count()
          << " |\n";
    pcout << table.str() << std::flush;
    previous_console_statistics = current;
  }

  // ============================================================================
  // write_ida_statistics  ->  ida_statistics.csv
  //
  // ida_mem is still alive after solve_dae() returns (it is freed in the IDA
  // destructor or the next reset), so the cumulative counters can be read
  // here.  One row per simulation, appended, so successive runs (e.g. a sweep
  // over the maximum BDF order) accumulate in the same file.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::write_ida_statistics(
    const SUNDIALS::IDA<VectorType> &ida,
    const double                     solve_wall_time) const
  {
    void *mem = internal_ida_access::get_ida_mem(ida);

    long int nst = 0, netf = 0, nni = 0, ncfn = 0;
    if (mem != nullptr)
      {
        IDAGetNumSteps(mem, &nst);                // accepted steps
        IDAGetNumErrTestFails(mem, &netf);        // error-test failures
        IDAGetNumNonlinSolvIters(mem, &nni);      // nonlinear iterations
        IDAGetNumNonlinSolvConvFails(mem, &ncfn); // nonlinear conv. failures
      }

    // Collective: the slowest rank defines the wall time of the solve.
    const double wall_time =
      Utilities::MPI::max(solve_wall_time, mpi_communicator_);

    collective_table_action(mpi_communicator_, [&]() {
      if (this_mpi_process != 0 || output_ida_statistics_csv_file.empty())
        return;

      // Derived averages over the whole run.
      const std::size_t n_outputs = ida_history.size();
      const double      nonlin_iters_per_step =
        nst > 0 ? static_cast<double>(nni) / static_cast<double>(nst) : 0.0;
      const double steps_per_output =
        n_outputs > 0 ?
          static_cast<double>(nst) / static_cast<double>(n_outputs) :
          0.0;
      const double nonlin_iters_per_output =
        n_outputs > 0 ?
          static_cast<double>(nni) / static_cast<double>(n_outputs) :
          0.0;

      TableOutput table;
      table.open(prepare_table_path(output_directory,
                                    output_ida_statistics_csv_file),
                 {{"max_order", ColumnType::integer},
                  {"wall_time", ColumnType::real},
                  {"n_steps", ColumnType::integer},
                  {"n_err_test_fails", ColumnType::integer},
                  {"n_nonlin_iters", ColumnType::integer},
                  {"n_nonlin_conv_fails", ColumnType::integer},
                  {"bdf1_steps", ColumnType::integer},
                  {"bdf2_steps", ColumnType::integer},
                  {"bdf3_steps", ColumnType::integer},
                  {"bdf4_steps", ColumnType::integer},
                  {"bdf5_steps", ColumnType::integer},
                  {"n_outputs", ColumnType::integer},
                  {"nonlin_iters_per_step", ColumnType::real},
                  {"steps_per_output", ColumnType::real},
                  {"nonlin_iters_per_output", ColumnType::real}},
                 true);
      write_table_row(table,
                      ida_parameters.maximum_order,
                      wall_time,
                      nst,
                      netf,
                      nni,
                      ncfn,
                      bdf_steps[1],
                      bdf_steps[2],
                      bdf_steps[3],
                      bdf_steps[4],
                      bdf_steps[5],
                      n_outputs,
                      nonlin_iters_per_step,
                      steps_per_output,
                      nonlin_iters_per_output);
      table.close();
    });
  }

  // ============================================================================
  // finalize_output
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::finalize_output(
    const SUNDIALS::IDA<VectorType> &ida,
    const double                     solve_wall_time)
  {
    poll_ida_internal_step(ida, /*resync_time=*/true); // catch the last step
    collective_table_action(mpi_communicator_, [&]() {
      close_csv_files();
      mass_log.close();
      ida_history_log.close();
      ida_internal_log.close();
    });
    write_ida_statistics(ida, solve_wall_time);
  }

  // ============================================================================
  // write_scaling_timings  ->  scaling_timings.csv
  //
  // Accumulated wall-clock time per TimerOutput section, tagged with the
  // process count.  Run the executable with mpirun -np 1, 2, 4, ...; each
  // invocation appends one row per section to the same CSV.
  // ============================================================================
  template <int dim, int spacedim>
  void
  BloodFlowSystem<dim, spacedim>::write_scaling_timings() const
  {
    const auto summary = computing_timer.get_summary_data(
      TimerOutput::OutputData::total_wall_time);

    collective_table_action(mpi_communicator_, [&]() {
      if (this_mpi_process != 0 || output_scaling_timings_csv_file.empty())
        return;

      TableOutput table;
      table.open(prepare_table_path(output_directory,
                                    output_scaling_timings_csv_file),
                 {{"n_mpi_processes", ColumnType::integer},
                  {"section", ColumnType::text},
                  {"wall_time", ColumnType::real}},
                 true);
      for (const auto &entry : summary)
        write_table_row(table, n_mpi_processes, entry.first, entry.second);
      table.close();
    });
  }

  // Explicit instantiation
  template class BloodFlowSystem<1, 3>;

} // namespace MetricFlowX
