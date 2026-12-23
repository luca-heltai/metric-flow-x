#include <metric_flow_x/condensed_jacobian.h>

#ifdef METRIC_FLOW_X_WITH_PETSC

#  include <deal.II/base/exceptions.h>
#  include <deal.II/base/mpi.h>

#  include <metric_flow_x/local_vector_access.h>

#  include <algorithm>
#  include <cmath>
#  include <string>

namespace MetricFlowX
{
  using namespace dealii;

  namespace
  {
    void
    check(const PetscErrorCode ierr, const char *what)
    {
      AssertThrow(ierr == 0,
                  ExcMessage(std::string("CondensedJacobian: ") + what +
                             " failed (PETSc error " + std::to_string(ierr) +
                             ")."));
    }

    // Use a MUMPS option for the reduced system unless the user set it.
    void
    set_default_option(const char *name, const char *value)
    {
      PetscBool set = PETSC_FALSE;
      check(PetscOptionsHasName(nullptr, nullptr, name, &set),
            "PetscOptionsHasName");
      if (!set)
        check(PetscOptionsSetValue(nullptr, name, value),
              "PetscOptionsSetValue");
    }

    // In-place LU with partial pivoting of a row-major n x n block, after
    // scaling every row to unit maximum (the momentum rows are many orders of
    // magnitude larger than the mass rows). Returns false if a row is zero or
    // a pivot is negligible relative to its column.
    bool
    factorize(double *a, int *pivots, double *row_scale, const unsigned int n)
    {
      for (unsigned int r = 0; r < n; ++r)
        {
          double m = 0.0;
          for (unsigned int c = 0; c < n; ++c)
            m = std::max(m, std::abs(a[r * n + c]));
          if (!(m > 0.0) || !std::isfinite(m))
            return false;
          row_scale[r] = 1.0 / m;
          for (unsigned int c = 0; c < n; ++c)
            a[r * n + c] *= row_scale[r];
        }
      double column_max[64];
      AssertThrow(n <= 64, ExcMessage("Cell block too large."));
      for (unsigned int c = 0; c < n; ++c)
        {
          column_max[c] = 0.0;
          for (unsigned int r = 0; r < n; ++r)
            column_max[c] = std::max(column_max[c], std::abs(a[r * n + c]));
        }
      for (unsigned int k = 0; k < n; ++k)
        {
          unsigned int p = k;
          for (unsigned int r = k + 1; r < n; ++r)
            if (std::abs(a[r * n + k]) > std::abs(a[p * n + k]))
              p = r;
          if (!(std::abs(a[p * n + k]) > 1e-14 * column_max[k]) ||
              !std::isfinite(a[p * n + k]))
            return false;
          pivots[k] = p;
          if (p != k)
            for (unsigned int c = 0; c < n; ++c)
              std::swap(a[k * n + c], a[p * n + c]);
          for (unsigned int r = k + 1; r < n; ++r)
            {
              const double l = (a[r * n + k] /= a[k * n + k]);
              for (unsigned int c = k + 1; c < n; ++c)
                a[r * n + c] -= l * a[k * n + c];
            }
        }
      return true;
    }

    // Solve with the factors of factorize(), overwriting x.
    void
    lu_solve(const double      *a,
             const int         *pivots,
             const double      *row_scale,
             double            *x,
             const unsigned int n)
    {
      for (unsigned int k = 0; k < n; ++k)
        x[k] *= row_scale[k];
      for (unsigned int k = 0; k < n; ++k)
        std::swap(x[k], x[pivots[k]]);
      for (unsigned int r = 1; r < n; ++r)
        for (unsigned int k = 0; k < r; ++k)
          x[r] -= a[r * n + k] * x[k];
      for (unsigned int r = n; r-- > 0;)
        {
          for (unsigned int k = r + 1; k < n; ++k)
            x[r] -= a[r * n + k] * x[k];
          x[r] /= a[r * n + r];
        }
    }
  } // namespace

  template <int dim, int spacedim>
  CondensedJacobian<dim, spacedim>::CondensedJacobian(
    const DoFHandler<dim, spacedim> &dof_handler,
    const IndexSet                  &owned_dofs,
    const IndexSet                  &relevant_dofs,
    const MatrixType                &pattern,
    MPI_Comm                         communicator,
    const std::vector<
      std::vector<std::pair<types::global_dof_index, types::global_dof_index>>>
      *junction_traces)
    : communicator(communicator)
    , owned_dofs(owned_dofs)
    , relevant_dofs(relevant_dofs)
  {
    std::vector<types::global_dof_index> ldofs, cell, traces;
    // Owned cells: (A_hat, U_hat) per face, whether the face is at the
    // boundary, and the capacitor pressure (or invalid).
    std::vector<std::array<types::global_dof_index, 4>> face_traces;
    std::vector<std::array<bool, 2>>                    face_at_boundary;
    std::vector<types::global_dof_index>                capacitor_dof;
    std::vector<bool> is_cell_unknown(owned_dofs.n_elements(), false);
    for (const auto &c : dof_handler.active_cell_iterators())
      {
        if (c->is_artificial())
          continue;
        const auto &fe = c->get_fe();
        ldofs.resize(fe.n_dofs_per_cell());
        c->get_dof_indices(ldofs);
        cell.clear();
        traces.clear();
        for (unsigned int i = 0; i < ldofs.size(); ++i)
          {
            const unsigned int component =
              fe.system_to_component_index(i).first;
            if (component < 2)
              cell.push_back(ldofs[i]);
            else if (component < 4)
              traces.push_back(ldofs[i]);
          }
        AssertThrow(traces.size() == n_traces,
                    ExcMessage("CondensedJacobian expects four face traces "
                               "per cell."));
        if (block_size == 0)
          block_size = cell.size();
        AssertThrow(cell.size() == block_size,
                    ExcMessage("CondensedJacobian expects the same number of "
                               "cell unknowns on every cell."));

        const unsigned int slot = relevant_traces.size() / n_traces;
        for (const auto dof : cell)
          relevant_cell_unknown[dof] = slot;
        relevant_traces.insert(relevant_traces.end(),
                               traces.begin(),
                               traces.end());
        if (c->is_locally_owned())
          {
            std::array<types::global_dof_index, 4> per_face;
            per_face.fill(numbers::invalid_dof_index);
            types::global_dof_index capacitor = numbers::invalid_dof_index;
            for (unsigned int i = 0; i < ldofs.size(); ++i)
              {
                const unsigned int component =
                  fe.system_to_component_index(i).first;
                if (component == 4)
                  capacitor = ldofs[i];
                if (component != 2 && component != 3)
                  continue;
                const unsigned int f = fe.has_support_on_face(i, 0) ? 0 : 1;
                per_face[2 * f + (component - 2)] = ldofs[i];
              }
            face_traces.push_back(per_face);
            face_at_boundary.push_back(
              {{c->face(0)->at_boundary(), c->face(1)->at_boundary()}});
            capacitor_dof.push_back(capacitor);
            cell_dofs.insert(cell_dofs.end(), cell.begin(), cell.end());
            trace_dofs.insert(trace_dofs.end(), traces.begin(), traces.end());
            for (const auto dof : cell)
              is_cell_unknown[owned_dofs.index_within_set(dof)] = true;
          }
      }

    // Reduced numbering: the owned non-cell DoFs, in ascending order.
    {
      unsigned int k = 0;
      for (const auto dof : owned_dofs)
        if (!is_cell_unknown[k++])
          owned_reduced.push_back(dof);
    }
    const PetscInt n_local = owned_reduced.size();
    reduced_begin          = 0;
    MPI_Exscan(&n_local, &reduced_begin, 1, MPIU_INT, MPI_SUM, communicator);
    if (Utilities::MPI::this_mpi_process(communicator) == 0)
      reduced_begin = 0;
    n_reduced = Utilities::MPI::sum(n_local, communicator);

    for (const auto dof : trace_dofs)
      {
        const auto it =
          std::lower_bound(owned_reduced.begin(), owned_reduced.end(), dof);
        AssertThrow(it != owned_reduced.end() && *it == dof,
                    ExcMessage("A trace of an owned cell is not owned."));
        trace_reduced_local.push_back(it - owned_reduced.begin());
      }

    {
      VectorType numbers(owned_dofs, communicator);
      {
        OwnedWriteAccess<VectorType> write(numbers);
        for (PetscInt k = 0; k < n_local; ++k)
          write.set(owned_reduced[k], static_cast<double>(reduced_begin + k));
      }
      reduced_number.reinit(owned_dofs, relevant_dofs, communicator);
      reduced_number = numbers;
    }

    for (unsigned int j = 0; j < n_traces; ++j)
      {
        coupling_owned[j].reinit(owned_dofs, communicator);
        coupling_ghosted[j].reinit(owned_dofs, relevant_dofs, communicator);
      }
    cell_solution_owned.reinit(owned_dofs, communicator);
    cell_solution_ghosted.reinit(owned_dofs, relevant_dofs, communicator);

    const std::size_t n_cells = cell_dofs.size() / std::max(block_size, 1u);

    // Row codes of the owned rows.
    AssertThrow(owned_dofs.is_contiguous(),
                ExcMessage("CondensedJacobian expects contiguous owned DoFs."));
    owned_first = owned_dofs.n_elements() > 0 ? *owned_dofs.begin() : 0;
    row_code.assign(owned_dofs.n_elements(), 0);
    for (std::size_t k = 0; k < owned_reduced.size(); ++k)
      row_code[owned_reduced[k] - owned_first] = -static_cast<long long>(k) - 1;
    for (std::size_t c = 0; c < n_cells; ++c)
      for (unsigned int i = 0; i < block_size; ++i)
        {
          const auto dof              = cell_dofs[c * block_size + i];
          row_code[dof - owned_first] = c * block_size + i;
          if (dof != cell_dofs[c * block_size] + i)
            cells_contiguous = false;
        }

    // Reduced numbers of the traces of all relevant cells.
    {
      const GhostedReadAccess<VectorType> number(reduced_number);
      relevant_trace_reduced.resize(relevant_traces.size());
      for (std::size_t e = 0; e < relevant_traces.size(); ++e)
        relevant_trace_reduced[e] =
          static_cast<PetscInt>(number(relevant_traces[e]));

      // Pattern of the reduced rows and the kind of every column.
      const Mat A = static_cast<Mat>(pattern);
      row_start.assign(1, 0);
      for (const auto row : owned_reduced)
        {
          PetscInt        ncols;
          const PetscInt *cols;
          check(MatGetRow(A, row, &ncols, &cols, nullptr), "MatGetRow");
          for (PetscInt e = 0; e < ncols; ++e)
            {
              const auto col  = static_cast<types::global_dof_index>(cols[e]);
              const auto cell = relevant_cell_unknown.find(col);
              row_column.push_back(col);
              if (cell != relevant_cell_unknown.end())
                row_column_kind.push_back(
                  -static_cast<long long>(cell->second) - 1);
              else
                {
                  AssertThrow(owned_dofs.is_element(col) ||
                                relevant_dofs.is_element(col),
                              ExcMessage("The Jacobian pattern couples to a "
                                         "DoF that is neither owned nor "
                                         "locally relevant."));
                  row_column_kind.push_back(
                    static_cast<long long>(number(col)));
                }
            }
          check(MatRestoreRow(A, row, &ncols, &cols, nullptr), "MatRestoreRow");
          AssertThrow(std::is_sorted(row_column.begin() + row_start.back(),
                                     row_column.end()),
                      ExcMessage("Unsorted matrix row."));
          row_start.push_back(row_column.size());
        }
      row_value.resize(row_column.size());
    }
    relevant_cell_unknown.clear();

    check(VecCreateMPI(communicator, n_local, n_reduced, &reduced_rhs),
          "VecCreateMPI");
    check(VecDuplicate(reduced_rhs, &reduced_solution), "VecDuplicate");

    if (junction_traces != nullptr)
      {
        const GhostedReadAccess<VectorType> number(reduced_number);
        const auto reduced = [&](const types::global_dof_index dof) {
          return static_cast<PetscInt>(number(dof));
        };
        std::vector<JunctionHeadReduction::Vessel> vessels(face_traces.size());
        for (std::size_t c = 0; c < face_traces.size(); ++c)
          {
            for (unsigned int f = 0; f < 2; ++f)
              {
                vessels[c].traces[f] = {reduced(face_traces[c][2 * f]),
                                        reduced(face_traces[c][2 * f + 1])};
                vessels[c].kind[f] =
                  face_at_boundary[c][f] ?
                    JunctionHeadReduction::FaceKind::boundary :
                    JunctionHeadReduction::FaceKind::interior;
              }
            if (capacitor_dof[c] != numbers::invalid_dof_index)
              vessels[c].capacitor = reduced(capacitor_dof[c]);
          }
        std::vector<JunctionHeadReduction::Junction> junctions;
        for (const auto &branches : *junction_traces)
          {
            JunctionHeadReduction::Junction J;
            for (const auto &[a, u] : branches)
              {
                J.a.push_back(reduced(a));
                J.u.push_back(reduced(u));
              }
            junctions.push_back(std::move(J));
          }
        junction_heads =
          std::make_unique<JunctionHeadReduction>(communicator,
                                                  reduced_begin,
                                                  n_local,
                                                  n_reduced,
                                                  vessels,
                                                  junctions,
                                                  relevant_trace_reduced);
        if (!junction_heads->supported())
          junction_heads.reset();
      }

    cell_block.resize(n_cells * block_size * block_size);
    pivots.resize(n_cells * block_size);
    row_scale.resize(n_cells * block_size);
    coupling.resize(n_cells * block_size * n_traces);
    cell_solution.resize(n_cells * block_size);

    // Leave analysis and ordering to MUMPS. Forcing parallel analysis fails
    // with INFOG(1) = -38 on builds without PT-Scotch or ParMETIS.
    set_default_option("-mfx_condensed_mat_mumps_icntl_20", "0");
  }

  template <int dim, int spacedim>
  CondensedJacobian<dim, spacedim>::~CondensedJacobian()
  {
    destroy_petsc_objects();
    if (reduced_rhs)
      VecDestroy(&reduced_rhs);
    if (reduced_solution)
      VecDestroy(&reduced_solution);
  }

  template <int dim, int spacedim>
  void
  CondensedJacobian<dim, spacedim>::destroy_petsc_objects()
  {
    if (ksp)
      KSPDestroy(&ksp);
    if (reduced_matrix)
      MatDestroy(&reduced_matrix);
    ksp            = nullptr;
    reduced_matrix = nullptr;
  }

  template <int dim, int spacedim>
  types::global_dof_index
  CondensedJacobian<dim, spacedim>::n_reduced_dofs() const
  {
    return n_reduced;
  }

  template <int dim, int spacedim>
  void
  CondensedJacobian<dim, spacedim>::begin_assembly()
  {
    ready        = false;
    entry_factor = 1.0;
    std::fill(cell_block.begin(), cell_block.end(), 0.0);
    std::fill(coupling.begin(), coupling.end(), 0.0);
    std::fill(row_value.begin(), row_value.end(), 0.0);
  }

  template <int dim, int spacedim>
  void
  CondensedJacobian<dim, spacedim>::add(const types::global_dof_index row,
                                        const types::global_dof_index col,
                                        const double                  value)
  {
    if (value == 0.0)
      return;
    AssertIndexRange(row - owned_first, row_code.size());
    const long long code = row_code[row - owned_first];
    const double    v    = entry_factor * value;
    if (code >= 0)
      {
        const unsigned int                   n   = block_size;
        const std::size_t                    c   = code / n;
        const unsigned int                   i   = code % n;
        const types::global_dof_index *const own = &cell_dofs[c * n];
        if (cells_contiguous)
          {
            if (col >= own[0] && col < own[0] + n)
              {
                cell_block[(c * n + i) * n + (col - own[0])] += v;
                return;
              }
          }
        else
          for (unsigned int j = 0; j < n; ++j)
            if (own[j] == col)
              {
                cell_block[(c * n + i) * n + j] += v;
                return;
              }
        const types::global_dof_index *const tr = &trace_dofs[c * n_traces];
        for (unsigned int j = 0; j < n_traces; ++j)
          if (tr[j] == col)
            {
              coupling[(c * n + i) * n_traces + j] += v;
              return;
            }
        AssertThrow(false,
                    ExcMessage("A cell row of the Jacobian couples to DoFs "
                               "outside its cell; cannot condense."));
      }
    const std::size_t k     = -code - 1;
    const auto        begin = row_column.begin() + row_start[k];
    const auto        end   = row_column.begin() + row_start[k + 1];
    const auto        it    = std::lower_bound(begin, end, col);
    AssertThrow(it != end && *it == col,
                ExcMessage("A Jacobian entry lies outside the sparsity pattern "
                           "of the condensed rows."));
    row_value[it - row_column.begin()] += v;
  }

  template <int dim, int spacedim>
  bool
  CondensedJacobian<dim, spacedim>::setup(const MatrixType &jacobian)
  {
    begin_assembly();
    const Mat A = static_cast<Mat>(jacobian);
    for (types::global_dof_index r = 0; r < row_code.size(); ++r)
      {
        const types::global_dof_index row = owned_first + r;
        PetscInt                      ncols;
        const PetscInt               *cols;
        const PetscScalar            *vals;
        check(MatGetRow(A, row, &ncols, &cols, &vals), "MatGetRow");
        for (PetscInt e = 0; e < ncols; ++e)
          add(row, cols[e], vals[e]);
        check(MatRestoreRow(A, row, &ncols, &cols, &vals), "MatRestoreRow");
      }
    return setup();
  }

  template <int dim, int spacedim>
  bool
  CondensedJacobian<dim, spacedim>::setup()
  {
    ready                      = false;
    const unsigned int n       = block_size;
    const std::size_t  n_cells = cell_dofs.size() / std::max(n, 1u);

    // ---- Cell blocks: J_cc = LU in place, G = J_cc^{-1} J_ct in place
    bool singular = false;
    {
      static_assert(n_traces == 4);
      std::array<OwnedWriteAccess<VectorType>, n_traces> coupling_write{
        {OwnedWriteAccess<VectorType>(coupling_owned[0]),
         OwnedWriteAccess<VectorType>(coupling_owned[1]),
         OwnedWriteAccess<VectorType>(coupling_owned[2]),
         OwnedWriteAccess<VectorType>(coupling_owned[3])}};
      std::vector<double> x(n);

      for (std::size_t c = 0; c < n_cells; ++c)
        {
          double *const block = &cell_block[c * n * n];
          if (!factorize(block, &pivots[c * n], &row_scale[c * n], n))
            {
              singular = true;
              break;
            }
          const types::global_dof_index *const own = &cell_dofs[c * n];
          for (unsigned int j = 0; j < n_traces; ++j)
            {
              for (unsigned int i = 0; i < n; ++i)
                x[i] = coupling[(c * n + i) * n_traces + j];
              lu_solve(block, &pivots[c * n], &row_scale[c * n], x.data(), n);
              for (unsigned int i = 0; i < n; ++i)
                {
                  coupling[(c * n + i) * n_traces + j] = x[i];
                  coupling_write[j].set(own[i], x[i]);
                }
            }
        }
    }
    if (Utilities::MPI::max(static_cast<int>(singular), communicator) != 0)
      return false;
    for (unsigned int j = 0; j < n_traces; ++j)
      coupling_ghosted[j] = coupling_owned[j];

    // ---- Rows of S and the J_tc entries of the owned reduced DoFs
    const std::array<GhostedReadAccess<VectorType>, n_traces> g{
      {GhostedReadAccess<VectorType>(coupling_ghosted[0]),
       GhostedReadAccess<VectorType>(coupling_ghosted[1]),
       GhostedReadAccess<VectorType>(coupling_ghosted[2]),
       GhostedReadAccess<VectorType>(coupling_ghosted[3])}};

    const std::size_t n_local = owned_reduced.size();
    std::vector<std::vector<std::pair<PetscInt, double>>> rows(n_local);
    jtc_start.assign(1, 0);
    jtc_entry.clear();
    for (std::size_t k = 0; k < n_local; ++k)
      {
        auto &row = rows[k];
        for (unsigned int e = row_start[k]; e < row_start[k + 1]; ++e)
          {
            const double value = row_value[e];
            if (value == 0.0)
              continue;
            const long long kind = row_column_kind[e];
            if (kind >= 0)
              {
                row.emplace_back(static_cast<PetscInt>(kind), value);
                continue;
              }
            jtc_entry.push_back(e);
            const std::size_t slot = -kind - 1;
            for (unsigned int j = 0; j < n_traces; ++j)
              row.emplace_back(relevant_trace_reduced[slot * n_traces + j],
                               -value * g[j](row_column[e]));
          }
        jtc_start.push_back(jtc_entry.size());

        // Sort by column and merge duplicates.
        std::sort(row.begin(), row.end(), [](const auto &a, const auto &b) {
          return a.first < b.first;
        });
        std::size_t out = 0;
        for (std::size_t e = 0; e < row.size(); ++e)
          if (out > 0 && row[out - 1].first == row[e].first)
            row[out - 1].second += row[e].second;
          else
            row[out++] = row[e];
        row.resize(out);
      }

    // ---- Junction heads if possible, otherwise S itself.
    if (junction_heads)
      {
        if (junction_heads->setup(rows))
          {
            ready = true;
            return true;
          }
        junction_heads.reset();
      }

    // ---- Pattern: reuse unless a new entry appears anywhere.
    bool fits = reduced_matrix != nullptr;
    if (fits)
      for (std::size_t k = 0; k < n_local && fits; ++k)
        {
          const PetscInt *begin = &pattern_column[pattern_start[k]];
          const PetscInt *end   = &pattern_column[0] + pattern_start[k + 1];
          for (const auto &[col, value] : rows[k])
            {
              (void)value;
              begin = std::lower_bound(begin, end, col);
              if (begin == end || *begin != col)
                {
                  fits = false;
                  break;
                }
            }
        }
    fits = Utilities::MPI::min(static_cast<int>(fits), communicator) != 0;
    build_reduced_matrix(rows, !fits);

    // ---- Factorize S (numeric only while the pattern is unchanged).
    check(KSPSetOperators(ksp, reduced_matrix, reduced_matrix),
          "KSPSetOperators");
    check(KSPSetUp(ksp), "KSPSetUp (MUMPS factorization of S)");
    PC pc;
    check(KSPGetPC(ksp, &pc), "KSPGetPC");
    PCFailedReason reason;
    check(PCGetFailedReason(pc, &reason), "PCGetFailedReason");
    AssertThrow(reason == PC_NOERROR,
                ExcMessage("CondensedJacobian: MUMPS failed to factorize the "
                           "reduced system."));
    ready = true;
    return true;
  }

  template <int dim, int spacedim>
  void
  CondensedJacobian<dim, spacedim>::build_reduced_matrix(
    const std::vector<std::vector<std::pair<PetscInt, double>>> &rows,
    const bool                                                   rebuild)
  {
    const std::size_t n_local = rows.size();
    if (rebuild)
      {
        // Union of the previous and the new pattern.
        std::vector<unsigned int> start(1, 0);
        std::vector<PetscInt>     columns;
        for (std::size_t k = 0; k < n_local; ++k)
          {
            const std::size_t first = columns.size();
            if (!pattern_start.empty())
              columns.insert(columns.end(),
                             pattern_column.begin() + pattern_start[k],
                             pattern_column.begin() + pattern_start[k + 1]);
            for (const auto &[col, value] : rows[k])
              {
                (void)value;
                columns.push_back(col);
              }
            std::sort(columns.begin() + first, columns.end());
            columns.erase(std::unique(columns.begin() + first, columns.end()),
                          columns.end());
            start.push_back(columns.size());
          }
        pattern_start.swap(start);
        pattern_column.swap(columns);

        destroy_petsc_objects();
        std::vector<PetscInt> diagonal(n_local), off_diagonal(n_local);
        const PetscInt        last = reduced_begin + n_local;
        for (std::size_t k = 0; k < n_local; ++k)
          for (unsigned int e = pattern_start[k]; e < pattern_start[k + 1]; ++e)
            ++(
              (pattern_column[e] >= reduced_begin && pattern_column[e] < last) ?
                diagonal[k] :
                off_diagonal[k]);
        check(MatCreateAIJ(communicator,
                           n_local,
                           n_local,
                           n_reduced,
                           n_reduced,
                           0,
                           diagonal.data(),
                           0,
                           off_diagonal.data(),
                           &reduced_matrix),
              "MatCreateAIJ");
        check(MatSetOption(reduced_matrix,
                           MAT_NEW_NONZERO_ALLOCATION_ERR,
                           PETSC_TRUE),
              "MatSetOption");

        check(KSPCreate(communicator, &ksp), "KSPCreate");
        check(KSPSetOptionsPrefix(ksp, "mfx_condensed_"),
              "KSPSetOptionsPrefix");
        check(KSPSetType(ksp, KSPPREONLY), "KSPSetType");
        PC pc;
        check(KSPGetPC(ksp, &pc), "KSPGetPC");
        check(PCSetType(pc, PCLU), "PCSetType");
        check(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS),
              "PCFactorSetMatSolverType");
        check(KSPSetFromOptions(ksp), "KSPSetFromOptions");
        ++pattern_builds;
      }

    // Every pattern entry is set, explicit zeros included, so the nonzero
    // structure (and with it the MUMPS analysis) stays the same.
    std::vector<PetscScalar> values;
    for (std::size_t k = 0; k < n_local; ++k)
      {
        const PetscInt  row   = reduced_begin + k;
        const PetscInt  count = pattern_start[k + 1] - pattern_start[k];
        const PetscInt *cols  = &pattern_column[0] + pattern_start[k];
        values.assign(count, 0.0);
        std::size_t e = 0;
        for (const auto &[col, value] : rows[k])
          {
            while (cols[e] != col)
              ++e;
            values[e] = value;
          }
        check(
          MatSetValues(
            reduced_matrix, 1, &row, count, cols, values.data(), INSERT_VALUES),
          "MatSetValues");
      }
    check(MatAssemblyBegin(reduced_matrix, MAT_FINAL_ASSEMBLY),
          "MatAssemblyBegin");
    check(MatAssemblyEnd(reduced_matrix, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");
  }

  template <int dim, int spacedim>
  void
  CondensedJacobian<dim, spacedim>::solve(const VectorType &r, VectorType &z)
  {
    AssertThrow(ready,
                ExcMessage("CondensedJacobian::solve() needs a successful "
                           "setup()."));
    const unsigned int n       = block_size;
    const std::size_t  n_cells = cell_dofs.size() / std::max(n, 1u);
    const GhostedReadAccess<VectorType> r_values(r);

    // z_c = J_cc^{-1} r_c on the owned cells, then its ghost values.
    {
      OwnedWriteAccess<VectorType> write(cell_solution_owned);
      for (std::size_t c = 0; c < n_cells; ++c)
        {
          double *const x = &cell_solution[c * n];
          for (unsigned int i = 0; i < n; ++i)
            x[i] = r_values(cell_dofs[c * n + i]);
          lu_solve(
            &cell_block[c * n * n], &pivots[c * n], &row_scale[c * n], x, n);
          for (unsigned int i = 0; i < n; ++i)
            write.set(cell_dofs[c * n + i], x[i]);
        }
    }
    cell_solution_ghosted = cell_solution_owned;

    // Reduced right-hand side r_t - J_tc z_c.
    {
      const GhostedReadAccess<VectorType> z_c(cell_solution_ghosted);
      PetscScalar                        *b;
      check(VecGetArray(reduced_rhs, &b), "VecGetArray");
      for (std::size_t k = 0; k < owned_reduced.size(); ++k)
        {
          double value = r_values(owned_reduced[k]);
          for (unsigned int e = jtc_start[k]; e < jtc_start[k + 1]; ++e)
            value -= row_value[jtc_entry[e]] * z_c(row_column[jtc_entry[e]]);
          b[k] = value;
        }
      check(VecRestoreArray(reduced_rhs, &b), "VecRestoreArray");
    }

    if (junction_heads)
      {
        const PetscScalar *b;
        PetscScalar       *x;
        check(VecGetArrayRead(reduced_rhs, &b), "VecGetArrayRead");
        check(VecGetArray(reduced_solution, &x), "VecGetArray");
        junction_heads->solve(b, x);
        check(VecRestoreArray(reduced_solution, &x), "VecRestoreArray");
        check(VecRestoreArrayRead(reduced_rhs, &b), "VecRestoreArrayRead");
      }
    else
      check(KSPSolve(ksp, reduced_rhs, reduced_solution),
            "KSPSolve (MUMPS solve with S)");

    // Reduced unknowns, then x_c = z_c - G x_t on the owned cells.
    const PetscScalar *x;
    check(VecGetArrayRead(reduced_solution, &x), "VecGetArrayRead");
    {
      OwnedWriteAccess<VectorType> write(z);
      for (std::size_t k = 0; k < owned_reduced.size(); ++k)
        write.set(owned_reduced[k], x[k]);
      for (std::size_t c = 0; c < n_cells; ++c)
        {
          double x_t[n_traces];
          for (unsigned int j = 0; j < n_traces; ++j)
            x_t[j] = x[trace_reduced_local[c * n_traces + j]];
          for (unsigned int i = 0; i < n; ++i)
            {
              double value = cell_solution[c * n + i];
              for (unsigned int j = 0; j < n_traces; ++j)
                value -= coupling[(c * n + i) * n_traces + j] * x_t[j];
              write.set(cell_dofs[c * n + i], value);
            }
        }
    }
    check(VecRestoreArrayRead(reduced_solution, &x), "VecRestoreArrayRead");
  }

  template class CondensedJacobian<1, 3>;
} // namespace MetricFlowX

#endif
