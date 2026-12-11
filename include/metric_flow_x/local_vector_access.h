#ifndef metric_flow_x_local_vector_access_h
#define metric_flow_x_local_vector_access_h

// Array access to distributed vectors for assembly loops.
//
// deal.II's element access to PETSc vectors (y(i), y[i], F(i) += v) costs one
// VecGetArray/VecRestoreArray or VecSetValues call per entry. These helpers
// get the local array once per assembly routine and then index it directly.
// For other vector types they forward to the element access, so code written
// against them runs with every backend.
//
// Both helpers assume that no other code changes the vector's storage while
// they are alive.

#include <deal.II/base/config.h>

#include <deal.II/base/exceptions.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/types.h>

#ifdef DEAL_II_WITH_PETSC
#  include <deal.II/lac/petsc_vector.h>

#  include <petscvec.h>
#endif

#include <type_traits>

namespace MetricFlowX
{
  // Read access to the owned and ghost entries of a vector.
  template <typename VectorType>
  class GhostedReadAccess
  {
  public:
    explicit GhostedReadAccess(const VectorType &vector)
      : vector(vector)
    {}

    double
    operator()(const dealii::types::global_dof_index i) const
    {
      return vector(i);
    }

  private:
    const VectorType &vector;
  };

  // Additive write access to the locally owned entries of a vector.
  template <typename VectorType>
  class OwnedWriteAccess
  {
  public:
    explicit OwnedWriteAccess(VectorType &vector)
      : vector(vector)
    {}

    void
    add(const dealii::types::global_dof_index i, const double value)
    {
      vector(i) += value;
    }

    void
    set(const dealii::types::global_dof_index i, const double value)
    {
      vector(i) = value;
    }

  private:
    VectorType &vector;
  };

#ifdef DEAL_II_WITH_PETSC
  // PETSc: the local form of a ghosted vector stores the owned range first,
  // then the ghost entries in the order of ghost_elements(), the layout that
  // deal.II's own element access relies on.
  template <>
  class GhostedReadAccess<dealii::PETScWrappers::MPI::Vector>
  {
  public:
    explicit GhostedReadAccess(const dealii::PETScWrappers::MPI::Vector &vector)
      : vector(static_cast<const Vec &>(vector))
      , ghosts(vector.has_ghost_elements() ? &vector.ghost_elements() : nullptr)
    {
      const auto range    = vector.local_range();
      begin               = range.first;
      end                 = range.second;
      PetscErrorCode ierr = VecGhostGetLocalForm(this->vector, &local);
      AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
      ierr = VecGetArrayRead(local != nullptr ? local : this->vector, &data);
      AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
    }

    ~GhostedReadAccess()
    {
      VecRestoreArrayRead(local != nullptr ? local : vector, &data);
      if (local != nullptr)
        VecGhostRestoreLocalForm(vector, &local);
    }

    GhostedReadAccess(const GhostedReadAccess &) = delete;
    GhostedReadAccess &
    operator=(const GhostedReadAccess &) = delete;

    double
    operator()(const dealii::types::global_dof_index i) const
    {
      if (i >= begin && i < end)
        return data[i - begin];
      Assert(ghosts != nullptr && ghosts->is_element(i),
             dealii::ExcMessage("The entry is neither owned nor a ghost."));
      return data[end - begin + ghosts->index_within_set(i)];
    }

  private:
    Vec                             vector;
    Vec                             local = nullptr;
    const dealii::IndexSet         *ghosts;
    dealii::types::global_dof_index begin, end;
    const PetscScalar              *data = nullptr;
  };

  template <>
  class OwnedWriteAccess<dealii::PETScWrappers::MPI::Vector>
  {
  public:
    explicit OwnedWriteAccess(dealii::PETScWrappers::MPI::Vector &vector)
      : vector(vector.petsc_vector())
    {
      const auto range          = vector.local_range();
      begin                     = range.first;
      end                       = range.second;
      const PetscErrorCode ierr = VecGetArray(this->vector, &data);
      AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
    }

    ~OwnedWriteAccess()
    {
      VecRestoreArray(vector, &data);
    }

    OwnedWriteAccess(const OwnedWriteAccess &) = delete;
    OwnedWriteAccess &
    operator=(const OwnedWriteAccess &) = delete;

    void
    add(const dealii::types::global_dof_index i, const double value)
    {
      AssertIndexRange(i - begin, end - begin);
      data[i - begin] += value;
    }

    void
    set(const dealii::types::global_dof_index i, const double value)
    {
      AssertIndexRange(i - begin, end - begin);
      data[i - begin] = value;
    }

  private:
    Vec                             vector;
    dealii::types::global_dof_index begin, end;
    PetscScalar                    *data = nullptr;
  };
#endif
} // namespace MetricFlowX

#endif
