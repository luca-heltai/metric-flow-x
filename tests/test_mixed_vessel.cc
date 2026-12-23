// Copyright (C) 2026 by the MetricFlowX authors
// SPDX-License-Identifier: MIT

#include <deal.II/base/mpi.h>

#include <metric_flow_x/mixed_vessel.h>

#include <cmath>

#include "tests.h"

using namespace dealii;
using namespace MetricFlowX;

namespace
{
  void
  check(const bool rcr)
  {
    MixedVessel::Parameters parameters;
    parameters.density             = 2.;
    parameters.friction            = .3;
    parameters.discharge_diffusion = .07;
    if (rcr)
      {
        parameters.proximal_resistance = .2;
        parameters.distal_resistance   = .4;
        parameters.capacitance         = .5;
        parameters.axial_exchange = MixedVessel::AxialExchange::mean_velocity;
      }
    const std::vector<double> lengths{.1, .2, .3, .4};
    MixedVessel               vessel(lengths, parameters);
    const auto               &owned = vessel.locally_owned_dofs();
    auto         state = vessel.make_state(), rate = vessel.make_state();
    auto         residual = vessel.make_state();
    const double area = .5, q = .25, reservoir = 1.;
    const double p_out = reservoir + q * (parameters.proximal_resistance +
                                          parameters.distal_resistance);
    double       s     = 0.;
    const auto   set =
      [&](VectorType &vector, const auto index, const double value) {
        if (owned.is_element(index))
          vector[index] = value;
      };
    for (unsigned int i = 0; i < lengths.size(); ++i)
      {
        set(state, vessel.area_index(i), area);
        set(state,
            vessel.pressure_index(i),
            p_out + parameters.density * parameters.friction * q *
                      (1. - s - .5 * lengths[i]) / (area * area));
        s += lengths[i];
      }
    for (unsigned int i = 0; i <= lengths.size(); ++i)
      set(state, vessel.discharge_index(i), q);
    if (rcr)
      set(state,
          vessel.capacitor_index(),
          reservoir + parameters.distal_resistance * q);
    state.compress(VectorOperation::insert);
    MixedVessel::Data wall{std::vector<double>(lengths.size(), area),
                           std::vector<double>(lengths.size(), 0.),
                           q,
                           reservoir};
    vessel.assemble(state, rate, wall, &residual);
    AssertThrow(residual.l2_norm() < 1.e-13, ExcInternalError());

    for (unsigned int i = 0; i < lengths.size(); ++i)
      wall.exchange[i] = .01 * (i + 1);
    auto direction = vessel.make_state(), direction_dot = vessel.make_state();
    for (const auto i : owned)
      {
        direction[i]     = std::sin(i + 1.) / 10.;
        direction_dot[i] = std::cos(i + 1.) / 10.;
      }
    direction.compress(VectorOperation::insert);
    direction_dot.compress(VectorOperation::insert);
    VectorType ghost_direction(owned,
                               vessel.locally_relevant_dofs(),
                               MPI_COMM_WORLD);
    ghost_direction          = direction;
    const auto &perturbation = static_cast<const VectorType &>(ghost_direction);
    auto        analytic     = vessel.make_state();
    vessel.assemble(
      state,
      rate,
      wall,
      &residual,
      [&](auto row, auto col, double value) {
        analytic[row] += value * perturbation[col];
      },
      [&](auto row, auto col, double value) {
        analytic[row] += value * direction_dot[col];
      },
      [&](auto row, auto col, double value) {
        analytic[row] += value * .02 * (col + 1);
      },
      [&](auto row, auto col, double value) {
        analytic[row] += value * .03 * (col + 1);
      });
    analytic.compress(VectorOperation::add);
    double mass = 0., expected = 0.;
    for (unsigned int i = 0; i < lengths.size(); ++i)
      {
        if (owned.is_element(vessel.area_index(i)))
          mass += lengths[i] * residual[vessel.area_index(i)];
        expected += lengths[i] * wall.exchange[i];
      }
    AssertThrow(std::abs(Utilities::MPI::sum(mass, MPI_COMM_WORLD) - expected) <
                  1.e-15,
                ExcInternalError());
    const double h    = 1.e-6;
    auto         plus = state, minus = state, dot_plus = rate, dot_minus = rate;
    plus.add(h, direction);
    minus.add(-h, direction);
    dot_plus.add(h, direction_dot);
    dot_minus.add(-h, direction_dot);
    auto wall_plus = wall, wall_minus = wall;
    for (unsigned int i = 0; i < lengths.size(); ++i)
      {
        wall_plus.area[i] += h * .02 * (i + 1);
        wall_minus.area[i] -= h * .02 * (i + 1);
        wall_plus.exchange[i] += h * .03 * (i + 1);
        wall_minus.exchange[i] -= h * .03 * (i + 1);
      }
    auto r_plus = vessel.make_state(), r_minus = vessel.make_state();
    vessel.assemble(plus, dot_plus, wall_plus, &r_plus);
    vessel.assemble(minus, dot_minus, wall_minus, &r_minus);
    r_plus -= r_minus;
    r_plus *= .5 / h;
    r_plus -= analytic;
    AssertThrow(r_plus.l2_norm() < 1.e-8 * analytic.l2_norm(),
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
  deallog
    << "Independent pressure, wall exchange, and both outlet Jacobians passed."
    << std::endl;
}
