// CondensedJacobian solves with the Newton matrix by eliminating the cell
// unknowns. Its solution must match a MUMPS solve with the full matrix, for
// several shifts alpha and both interior transmissions, whether the entries
// come from the assembled matrix or are assembled straight into the
// condensation (assemble_jacobian_into). Later Jacobians reuse the reduced
// pattern (and with it the MUMPS analysis). A singular cell block must be
// reported on all ranks instead of being factorized.
#include <deal.II/base/mpi.h>

#include <deal.II/lac/petsc_solver.h>

#include <metric_flow_x/blood_flow_system.h>
#include <metric_flow_x/condensed_jacobian.h>

#include <cmath>
#include <tuple>

#include "tests.h"

using namespace dealii;
using namespace MetricFlowX;

void
test()
{
#if defined(METRIC_FLOW_X_WITH_PETSC) && defined(DEAL_II_PETSC_WITH_MUMPS)
  BloodFlowSystem<1, 3> problem;
  problem.initialize_params(PRM_DIR "aortic.prm");
  deallog.depth_console(0);
  deallog.depth_file(10);

  problem.create_triangulation();
  problem.setup_system();
  problem.initialize_terminal_capacitors();
  problem.build_per_cell_mass_inv();
  const double t = problem.ida_parameters.initial_time;
  problem.compute_initial_solution(problem.solution, t);
  problem.initialize_trace_unknowns(problem.solution, t);

  // A state away from rest, so that the flux terms couple all unknowns.
  auto y = problem.make_state();
  y      = problem.solution;
  for (const auto i : problem.locally_owned_dofs_)
    y(i) *= 1.0 + 0.05 * std::sin(0.37 * i);
  y.compress(VectorOperation::insert);
  auto ydot = problem.make_state();
  ydot      = 0.0;

  CondensedJacobian<1, 3> condensed(problem.dof_handler_,
                                    problem.locally_owned_dofs_,
                                    problem.locally_relevant_dofs_,
                                    problem.jacobian_matrix,
                                    problem.mpi_communicator_);
  AssertThrow(condensed.n_reduced_dofs() < problem.n_total_dofs,
              ExcMessage("The cell unknowns must be eliminated."));

  auto r = problem.make_state();
  for (const auto i : problem.locally_owned_dofs_)
    r(i) = std::cos(1.3 * i) + 0.1;
  r.compress(VectorOperation::insert);

  using Transmission = BloodFlowSystem<1, 3>::InteriorTransmission;
  for (const auto &[transmission, alpha, local] :
       {std::tuple{Transmission::state, 1e5, false},
        std::tuple{Transmission::state, 1e5, true},
        std::tuple{Transmission::state, 2e3, true},
        std::tuple{Transmission::state, 7e6, true},
        std::tuple{Transmission::flux, 1e5, false},
        std::tuple{Transmission::flux, 1e5, true}})
    {
      problem.set_interior_transmission(transmission);
      if (local)
        {
          condensed.begin_assembly();
          problem.assemble_jacobian_into(t, y, ydot, alpha, condensed);
          AssertThrow(condensed.setup(),
                      ExcMessage("Condensation failed with a mass term."));
        }
      problem.assemble_jacobian(t, y, ydot, alpha);
      if (!local)
        AssertThrow(condensed.setup(problem.jacobian_matrix),
                    ExcMessage("Condensation failed with a mass term."));

      auto z = problem.make_state();
      condensed.solve(r, z);

      SolverControl                    control(1, 0);
      PETScWrappers::SparseDirectMUMPS mumps(control);
      auto                             z_full = problem.make_state();
      mumps.solve(problem.jacobian_matrix, z_full, r);

      // The condensed solution must agree with MUMPS and solve J z = r as
      // well as MUMPS does (the Jacobian is badly scaled, so neither residual
      // is near round-off).
      const auto relative_residual = [&](const VectorType &x) {
        auto residual = problem.make_state();
        problem.jacobian_matrix.vmult(residual, x);
        residual -= r;
        return residual.l2_norm() / r.l2_norm();
      };
      const double residual_condensed = relative_residual(z);
      const double residual_full      = relative_residual(z_full);
      z -= z_full;
      const double difference = z.l2_norm() / z_full.l2_norm();
      AssertThrow(difference < 1e-10 &&
                    residual_condensed < 10 * residual_full + 1e-14,
                  ExcMessage("Condensed solve differs from MUMPS: difference " +
                             Utilities::to_string(difference) + ", residuals " +
                             Utilities::to_string(residual_condensed) + " vs " +
                             Utilities::to_string(residual_full)));
      deallog << (transmission == Transmission::state ? "state" : "flux")
              << " transmission, alpha " << alpha
              << (local ? ", local assembly" : ", from matrix")
              << ": matches MUMPS" << std::endl;
    }
  problem.jacobian_matrix = 0.0;
  AssertThrow(!condensed.setup(problem.jacobian_matrix),
              ExcMessage("A zero cell block must be reported as singular."));
  deallog << "Zero Jacobian: reported as singular" << std::endl;

  deallog << "Reduced pattern builds: " << condensed.n_pattern_builds()
          << std::endl;
#else
  AssertThrow(false,
              ExcMessage("This test requires the PETSc backend with MUMPS."));
#endif
}

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  initlog();
  test();
}
