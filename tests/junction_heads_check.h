// Shared check of the junction-head tests: CondensedJacobian with junction
// traces solves the trace system through one head unknown per junction
// (JunctionHeadReduction). Its solution must match a MUMPS solve with the
// full Jacobian. Each test sets JUNCTION_HEADS_FIXTURE and
// JUNCTION_HEADS_REFINEMENTS before including this file (one network per
// test: several BloodFlowSystem objects in one process are not supported).
#include <deal.II/base/mpi.h>

#include <deal.II/lac/petsc_solver.h>

#include <metric_flow_x/blood_flow_system.h>
#include <metric_flow_x/condensed_jacobian.h>

#include <cmath>
#include <string>

#include "tests.h"

using namespace dealii;
using namespace MetricFlowX;

void
test()
{
#if defined(METRIC_FLOW_X_WITH_PETSC) && defined(DEAL_II_PETSC_WITH_MUMPS)
  const std::string  fixture     = JUNCTION_HEADS_FIXTURE;
  const unsigned int refinements = JUNCTION_HEADS_REFINEMENTS;
  {
    BloodFlowSystem<1, 3> problem;
    problem.initialize_params(PRM_DIR + fixture + ".prm");
    deallog.depth_console(0);
    deallog.depth_file(10);
    problem.n_global_refinements = refinements;

    problem.create_triangulation();
    problem.setup_system();
    problem.initialize_terminal_capacitors();
    problem.build_per_cell_mass_inv();
    const double t = problem.ida_parameters.initial_time;
    problem.compute_initial_solution(problem.solution, t);
    problem.initialize_trace_unknowns(problem.solution, t);

    auto y = problem.make_state();
    y      = problem.solution;
    for (const auto i : problem.locally_owned_dofs_)
      y(i) *= 1.0 + 0.05 * std::sin(0.37 * i);
    y.compress(VectorOperation::insert);
    auto ydot = problem.make_state();
    ydot      = 0.0;

    const auto              junction_traces = problem.junction_trace_dofs();
    CondensedJacobian<1, 3> condensed(problem.dof_handler_,
                                      problem.locally_owned_dofs_,
                                      problem.locally_relevant_dofs_,
                                      problem.jacobian_matrix,
                                      problem.mpi_communicator_,
                                      &junction_traces);

    auto r = problem.make_state();
    for (const auto i : problem.locally_owned_dofs_)
      r(i) = std::cos(1.3 * i) + 0.1;
    r.compress(VectorOperation::insert);

    for (const double alpha : {1e5, 3e3})
      {
        condensed.begin_assembly();
        problem.assemble_jacobian_into(t, y, ydot, alpha, condensed);
        AssertThrow(condensed.setup(), ExcMessage("Condensation failed."));
        auto z = problem.make_state();
        condensed.solve(r, z);

        problem.assemble_jacobian(t, y, ydot, alpha);
        SolverControl                    control(1, 0);
        PETScWrappers::SparseDirectMUMPS mumps(control);
        auto                             z_full = problem.make_state();
        mumps.solve(problem.jacobian_matrix, z_full, r);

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
        // The Jacobian is badly scaled: a difference at round-off level can
        // still leave a residual of 1e-9, so the residual is only a sanity
        // check.
        AssertThrow(difference < 1e-10 && residual_condensed < 1e-6,
                    ExcMessage("Junction-head solve differs from MUMPS: "
                               "difference " +
                               Utilities::to_string(difference) +
                               ", residuals " +
                               Utilities::to_string(residual_condensed) +
                               " vs " + Utilities::to_string(residual_full)));
        deallog << fixture << ", " << refinements << " refinements, alpha "
                << alpha << ": "
                << (condensed.uses_junction_heads() ? "junction heads" :
                                                      "traces")
                << ", " << condensed.n_factorized_dofs() << " of "
                << problem.n_total_dofs << " unknowns factorized, matches MUMPS"
                << std::endl;
      }
  }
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
