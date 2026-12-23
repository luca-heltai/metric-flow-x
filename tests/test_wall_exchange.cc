// Copyright (C) 2026 by the MetricFlowX authors
// SPDX-License-Identifier: MIT

#include <deal.II/base/mpi.h>

#include <metric_flow_x/blood_flow_system.h>

#include <cmath>
#include <fstream>

#include "tests.h"

using namespace dealii;
using namespace MetricFlowX;

namespace
{
  using Flow = BloodFlowSystem<1, 3>;

  void
  check(const bool carries_velocity)
  {
    ParameterAcceptor::clear();
    const auto comm = MPI_COMM_WORLD;
    const auto file =
      carries_velocity ? "mean_velocity.prm" : "zero_momentum.prm";
    if (Utilities::MPI::this_mpi_process(comm) == 0)
      {
        std::ifstream input(PRM_DIR "constant.prm");
        AssertThrow(input, ExcIO());
        std::ofstream output(file);
        output << input.rdbuf();
        output << "\nsubsection MetricFlowSystem<1, 3>\n"
               << "  set Wall exchange momentum = "
               << (carries_velocity ? "mean_velocity" : "zero_axial_momentum")
               << "\nend\n";
      }
    MPI_Barrier(comm);

    Flow flow(comm);
    flow.initialize_params(file, "");
    flow.setup();
    auto y = flow.make_state(), direction = flow.make_state();
    y                 = 0.;
    direction         = 0.;
    const double area = .05, velocity = .4;
    for (const auto i : flow.component_dofs(Flow::Component::area))
      if (flow.locally_owned_dofs().is_element(i))
        {
          y[i]         = area;
          direction[i] = .02;
        }
    for (const auto i : flow.component_dofs(Flow::Component::velocity))
      if (flow.locally_owned_dofs().is_element(i))
        {
          y[i]         = velocity;
          direction[i] = -.1;
        }
    y.compress(VectorOperation::insert);
    direction.compress(VectorOperation::insert);
    const auto rate = [](const Flow::WallExchangePoint &point) {
      return 2. + point.location.point.norm_square();
    };
    double native_integral = 0.;
    flow.visit_wall_exchange_points(0., [&](const auto &point) {
      native_integral += point.weight * rate(point);
    });
    const double sample_step = 1.e-6;
    auto         sample_plus = y, sample_minus = y;
    sample_plus.add(sample_step, direction);
    sample_minus.add(-sample_step, direction);
    flow.visit_wall_exchange_points(0., [&](const auto &point) {
      const auto pressure = flow.wall_exchange_pressure(point, y);
      AssertThrow(std::abs(pressure.value -
                           flow.pressure(area, point.location.vessel_id)) <
                    1.e-10 * std::abs(pressure.value),
                  ExcInternalError());
      double analytic = 0.;
      for (const auto &[index, value] : pressure.area_derivative)
        analytic += direction[index] * value;
      const double fd =
        (flow.wall_exchange_pressure(point, sample_plus).value -
         flow.wall_exchange_pressure(point, sample_minus).value) /
        (2. * sample_step);
      AssertThrow(std::abs(fd - analytic) < 1.e-8 * std::abs(analytic),
                  ExcInternalError());
    });
    native_integral = Utilities::MPI::sum(native_integral, comm);

    auto residual = flow.make_state();
    residual      = 0.;
    flow.add_wall_exchange_residual(0., y, rate, residual);
    double area_sum = 0., velocity_sum = 0.;
    for (const auto i : flow.locally_owned_dofs())
      if (flow.component_dofs(Flow::Component::area).is_element(i))
        area_sum += residual[i];
      else if (flow.component_dofs(Flow::Component::velocity).is_element(i))
        velocity_sum += residual[i];
      else
        AssertThrow(residual[i] == 0., ExcInternalError());
    AssertThrow(std::abs(Utilities::MPI::sum(area_sum, comm) -
                         native_integral) < 1.e-12 * native_integral,
                ExcInternalError());
    const double expected =
      carries_velocity ? 0. : -velocity / area * native_integral;
    AssertThrow(std::abs(Utilities::MPI::sum(velocity_sum, comm) - expected) <
                  1.e-12 * native_integral,
                ExcInternalError());

    // Perturb the external exchange amplitude independently of native area
    // and velocity. This checks both visitors through the full residual.
    auto derivative = flow.make_state();
    derivative      = 0.;
    flow.visit_wall_exchange_jacobian(
      0.,
      y,
      rate,
      [&](const auto &point) {
        return std::vector<std::pair<types::global_dof_index, double>>{
          {0, rate(point)}};
      },
      [&](const auto row, const auto col, const double value) {
        derivative[row] += value * direction[col];
      },
      [&](const auto row, const auto col, const double value) {
        AssertThrow(col == 0, ExcInternalError());
        derivative[row] += .7 * value;
      });
    derivative.compress(VectorOperation::add);
    const double step = 1.e-6;
    auto         plus = y, minus = y;
    plus.add(step, direction);
    minus.add(-step, direction);
    auto r_plus = flow.make_state(), r_minus = flow.make_state();
    r_plus  = 0.;
    r_minus = 0.;
    flow.add_wall_exchange_residual(
      0.,
      plus,
      [&](const auto &point) { return (1. + .7 * step) * rate(point); },
      r_plus);
    flow.add_wall_exchange_residual(
      0.,
      minus,
      [&](const auto &point) { return (1. - .7 * step) * rate(point); },
      r_minus);
    r_plus -= r_minus;
    r_plus *= .5 / step;
    r_plus -= derivative;
    AssertThrow(r_plus.l2_norm() < 1.e-8 * derivative.l2_norm(),
                ExcInternalError());
  }
} // namespace

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  initlog();
  check(false);
  check(true);
  deallog.depth_file(10);
  deallog << "Conservative wall exchange and both momentum Jacobians passed."
          << std::endl;
}
