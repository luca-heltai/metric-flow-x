// Copyright (C) 2026 by the MetricFlowX authors
// SPDX-License-Identifier: MIT

#ifndef metric_flow_x_mixed_vessel_h
#define metric_flow_x_mixed_vessel_h

#include <metric_flow_x/blood_flow_system.h>

namespace MetricFlowX
{
  /** Staggered mixed equations on a single vessel. Area and blood pressure
   * are cell values and discharge is a face value. A wall model supplies
   * the target area independently of the blood pressure. The axial equation
   * uses a conservative flux through the faces of the momentum control
   * volumes. No tube law or tube-law wave speed enters these equations.
   */
  class MixedVessel
  {
  public:
    enum class AxialExchange
    {
      zero_axial_momentum,
      mean_velocity
    };

    struct Parameters
    {
      double        density             = 1060.;
      double        friction            = 0.;
      double        discharge_diffusion = 0.;
      double        proximal_resistance = 0.;
      double        distal_resistance   = 0.;
      double        capacitance         = 0.;
      AxialExchange axial_exchange      = AxialExchange::zero_axial_momentum;
    };

    using Index = dealii::types::global_dof_index;
    using Entry = std::function<void(Index, Index, double)>;

    struct Data
    {
      std::vector<double> area, exchange;
      double              inlet_discharge;
      double              terminal_pressure;
    };

    MixedVessel(std::vector<double> cell_lengths,
                const Parameters   &parameters,
                MPI_Comm            comm = MPI_COMM_WORLD);

    Index
    n_cells() const;
    Index
    area_index(Index cell) const;
    Index
    discharge_index(Index face) const;
    Index
    pressure_index(Index cell) const;
    Index
    capacitor_index() const;
    bool
    has_capacitor() const;

    const dealii::IndexSet &
    locally_owned_dofs() const;
    const dealii::IndexSet &
    locally_relevant_dofs() const;
    VectorType
    make_state() const;

    /** Right-hand data and their derivatives are supplied by the wall model.
     * Positive exchange denotes volume leaving per unit time and length.
     * terminal_pressure is the prescribed outlet pressure or the reservoir
     * pressure downstream of an RCR terminal. All rows use owned vectors.
     * Visitors receive native state and rate entries and derivatives with
     * respect to each cell's target area and exchange, respectively.
     */
    void
    assemble(const VectorType &state,
             const VectorType &rate,
             const Data       &data,
             VectorType       *residual,
             const Entry      &state_jacobian    = {},
             const Entry      &rate_jacobian     = {},
             const Entry      &area_jacobian     = {},
             const Entry      &exchange_jacobian = {}) const;

  private:
    std::vector<double> lengths;
    Parameters          parameters;
    MPI_Comm            comm;
    dealii::IndexSet    owned, relevant;
  };
} // namespace MetricFlowX

#endif
