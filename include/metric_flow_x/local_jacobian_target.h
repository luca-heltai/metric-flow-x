#ifndef metric_flow_x_local_jacobian_target_h
#define metric_flow_x_local_jacobian_target_h

#include <deal.II/base/types.h>

namespace MetricFlowX
{
  /**
   * Receiver of Jacobian entries that does not store them in a distributed
   * sparse matrix, e.g. the per-cell blocks and reduced rows of
   * CondensedJacobian. Rows are always locally owned; adding to an entry that
   * the receiver cannot represent is an error unless the value is zero.
   */
  class LocalJacobianTarget
  {
  public:
    virtual ~LocalJacobianTarget() = default;

    virtual void
    add(dealii::types::global_dof_index row,
        dealii::types::global_dof_index column,
        double                          value) = 0;

    // Factor applied to every following entry (e.g. -1 for the negated state
    // Jacobian, alpha for the derivative Jacobian).
    void
    set_entry_factor(const double factor)
    {
      entry_factor = factor;
    }

    virtual void
    add_row(dealii::types::global_dof_index        row,
            unsigned int                           n_columns,
            const dealii::types::global_dof_index *columns,
            const double                          *values)
    {
      for (unsigned int c = 0; c < n_columns; ++c)
        if (values[c] != 0.0)
          add(row, columns[c], values[c]);
    }

  protected:
    double entry_factor = 1.0;
  };
} // namespace MetricFlowX

#endif
