// Copyright (C) 2026 by the MetricFlowX authors
// SPDX-License-Identifier: MIT

#include <metric_flow_x/local_vector_access.h>
#include <metric_flow_x/mixed_vessel.h>

#include <cmath>

namespace MetricFlowX
{
  using namespace dealii;

  MixedVessel::MixedVessel(std::vector<double> cell_lengths,
                           const Parameters   &parameters,
                           const MPI_Comm      comm)
    : lengths(std::move(cell_lengths))
    , parameters(parameters)
    , comm(comm)
  {
    AssertThrow(!lengths.empty(),
                ExcMessage("The vessel needs at least one cell."));
    for (const double length : lengths)
      AssertThrow(std::isfinite(length) && length > 0.,
                  ExcMessage("Invalid cell length."));
    AssertThrow(
      parameters.density > 0. && parameters.friction >= 0. &&
        parameters.discharge_diffusion >= 0. &&
        parameters.proximal_resistance >= 0. &&
        parameters.distal_resistance >= 0. && parameters.capacitance >= 0. &&
        ((parameters.capacitance > 0. && parameters.distal_resistance > 0.) ||
         (parameters.capacitance == 0. && parameters.distal_resistance == 0. &&
          parameters.proximal_resistance == 0.)),
      ExcMessage("Specify a pressure outlet or a valid RCR outlet."));
    const Index size  = capacitor_index() + has_capacitor();
    const auto  rank  = Utilities::MPI::this_mpi_process(comm);
    const auto  ranks = Utilities::MPI::n_mpi_processes(comm);
    owned.set_size(size);
    owned.add_range(size * rank / ranks, size * (rank + 1) / ranks);
    relevant = owned;
    for (Index cell = 0; cell < n_cells(); ++cell)
      if (owned.is_element(area_index(cell)))
        {
          relevant.add_index(discharge_index(cell));
          relevant.add_index(discharge_index(cell + 1));
        }
    for (Index cell = 0; cell < n_cells(); ++cell)
      if (owned.is_element(pressure_index(cell)))
        relevant.add_index(area_index(cell));
    for (Index face = 1; face <= n_cells(); ++face)
      if (owned.is_element(discharge_index(face)))
        {
          relevant.add_index(area_index(face - 1));
          relevant.add_index(discharge_index(face - 1));
          relevant.add_index(pressure_index(face - 1));
          if (face < n_cells())
            {
              relevant.add_index(area_index(face));
              relevant.add_index(pressure_index(face));
              relevant.add_index(discharge_index(face + 1));
            }
          else if (has_capacitor())
            relevant.add_index(capacitor_index());
        }
    if (has_capacitor() && owned.is_element(capacitor_index()))
      relevant.add_index(discharge_index(n_cells()));
    relevant.compress();
  }

  MixedVessel::Index
  MixedVessel::n_cells() const
  {
    return lengths.size();
  }
  MixedVessel::Index
  MixedVessel::area_index(const Index cell) const
  {
    return cell;
  }
  MixedVessel::Index
  MixedVessel::discharge_index(const Index face) const
  {
    return n_cells() + face;
  }
  MixedVessel::Index
  MixedVessel::pressure_index(const Index cell) const
  {
    return 2 * n_cells() + 1 + cell;
  }
  MixedVessel::Index
  MixedVessel::capacitor_index() const
  {
    return 3 * n_cells() + 1;
  }
  bool
  MixedVessel::has_capacitor() const
  {
    return parameters.capacitance > 0.;
  }

  const IndexSet &
  MixedVessel::locally_owned_dofs() const
  {
    return owned;
  }
  const IndexSet &
  MixedVessel::locally_relevant_dofs() const
  {
    return relevant;
  }

  VectorType
  MixedVessel::make_state() const
  {
    return VectorType(owned, comm);
  }

  void
  MixedVessel::assemble(const VectorType &state,
                        const VectorType &rate,
                        const Data       &data,
                        VectorType       *residual,
                        const Entry      &state_jacobian,
                        const Entry      &rate_jacobian,
                        const Entry      &area_jacobian,
                        const Entry      &exchange_jacobian) const
  {
    AssertDimension(data.area.size(), n_cells());
    AssertDimension(data.exchange.size(), n_cells());
    VectorType ghosted(owned, relevant, comm);
    ghosted = state;
    const GhostedReadAccess<VectorType> y(ghosted), ydot(rate);
    unsigned int                        invalid = 0;
    for (Index cell = 0; cell < n_cells(); ++cell)
      if (owned.is_element(area_index(cell)) && !(y(area_index(cell)) > 0.))
        invalid = 1;
    AssertThrow(Utilities::MPI::max(invalid, comm) == 0,
                ExcMessage("All cross sections must have positive area."));
    if (residual)
      *residual = 0.;
    const auto value = [&](Index row, double value) {
      if (residual)
        (*residual)[row] = value;
    };
    const auto entry =
      [](const Entry &operation, Index row, Index col, double value) {
        if (operation && value != 0.)
          operation(row, col, value);
      };
    const auto area      = [&](Index cell) { return y(area_index(cell)); };
    const auto discharge = [&](Index face) { return y(discharge_index(face)); };
    const auto pressure  = [&](Index cell) { return y(pressure_index(cell)); };

    for (Index cell = 0; cell < n_cells(); ++cell)
      {
        const Index  row   = area_index(cell);
        const double inv_h = 1. / lengths[cell];
        if (owned.is_element(row))
          {
            value(row,
                  ydot(row) + (discharge(cell + 1) - discharge(cell)) * inv_h +
                    data.exchange[cell]);
            entry(state_jacobian, row, discharge_index(cell), -inv_h);
            entry(state_jacobian, row, discharge_index(cell + 1), inv_h);
            entry(rate_jacobian, row, row, 1.);
            entry(exchange_jacobian, row, cell, 1.);
          }
        const Index constraint = pressure_index(cell);
        if (owned.is_element(constraint))
          {
            value(constraint, area(cell) - data.area[cell]);
            entry(state_jacobian, constraint, row, 1.);
            entry(area_jacobian, constraint, cell, -1.);
          }
      }

    if (const Index inlet = discharge_index(0); owned.is_element(inlet))
      {
        value(inlet, discharge(0) - data.inlet_discharge);
        entry(state_jacobian, inlet, inlet, 1.);
      }
    for (Index face = 1; face <= n_cells(); ++face)
      {
        const Index row = discharge_index(face);
        if (!owned.is_element(row))
          continue;
        const Index  left     = face - 1;
        const bool   terminal = face == n_cells();
        const Index  right    = terminal ? left : face;
        const double a        = .5 * (area(left) + area(right));
        const double inv_h =
          2. / (lengths[left] + (terminal ? 0. : lengths[right]));
        const double q = discharge(face);
        const double p_right =
          terminal ?
            (has_capacitor() ?
               y(capacitor_index()) + parameters.proximal_resistance * q :
               data.terminal_pressure) :
            pressure(right);
        const double dp =
          (p_right - pressure(left)) * inv_h / parameters.density;
        const double exchange =
          parameters.axial_exchange == AxialExchange::mean_velocity ?
            .5 * (data.exchange[left] + data.exchange[right]) :
            0.;
        double momentum =
          ydot(row) + a * dp + (parameters.friction + exchange) * q / a;
        const auto add_flux = [&](const Index cell, const double sign) {
          const double qbar = .5 * (discharge(cell) + discharge(cell + 1));
          const double diffusion =
            parameters.discharge_diffusion / lengths[cell];
          momentum +=
            sign * (qbar * qbar / area(cell) -
                    diffusion * (discharge(cell + 1) - discharge(cell)));
          entry(state_jacobian,
                row,
                area_index(cell),
                -sign * qbar * qbar / (area(cell) * area(cell)));
          entry(state_jacobian,
                row,
                discharge_index(cell),
                sign * (qbar / area(cell) + diffusion));
          entry(state_jacobian,
                row,
                discharge_index(cell + 1),
                sign * (qbar / area(cell) - diffusion));
        };
        add_flux(left, -inv_h);
        if (!terminal)
          add_flux(right, inv_h);
        else
          {
            momentum += inv_h * q * q / a;
            entry(state_jacobian,
                  row,
                  area_index(left),
                  -inv_h * q * q / (a * a));
            entry(state_jacobian, row, row, 2. * inv_h * q / a);
            if (has_capacitor())
              {
                entry(state_jacobian,
                      row,
                      row,
                      a * inv_h * parameters.proximal_resistance /
                        parameters.density);
                entry(state_jacobian,
                      row,
                      capacitor_index(),
                      a * inv_h / parameters.density);
              }
          }
        value(row, momentum);
        entry(rate_jacobian, row, row, 1.);
        entry(state_jacobian, row, row, (parameters.friction + exchange) / a);
        entry(state_jacobian,
              row,
              pressure_index(left),
              -a * inv_h / parameters.density);
        if (!terminal)
          entry(state_jacobian,
                row,
                pressure_index(right),
                a * inv_h / parameters.density);
        for (const Index cell : {left, right})
          {
            entry(state_jacobian,
                  row,
                  area_index(cell),
                  .5 * (dp - (parameters.friction + exchange) * q / (a * a)));
            if (parameters.axial_exchange == AxialExchange::mean_velocity)
              entry(exchange_jacobian, row, cell, .5 * q / a);
          }
      }
    if (has_capacitor() && owned.is_element(capacitor_index()))
      {
        const auto   row   = capacitor_index();
        const double inv_R = 1. / parameters.distal_resistance;
        value(row,
              parameters.capacitance * ydot(row) +
                (y(row) - data.terminal_pressure) * inv_R -
                discharge(n_cells()));
        entry(rate_jacobian, row, row, parameters.capacitance);
        entry(state_jacobian, row, row, inv_R);
        entry(state_jacobian, row, discharge_index(n_cells()), -1.);
      }
    if (residual)
      residual->compress(VectorOperation::insert);
  }
} // namespace MetricFlowX
