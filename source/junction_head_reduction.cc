#include <metric_flow_x/junction_head_reduction.h>

#ifdef METRIC_FLOW_X_WITH_PETSC

#  include <deal.II/base/exceptions.h>
#  include <deal.II/base/mpi.h>

#  include <metric_flow_x/local_vector_access.h>

#  include <algorithm>
#  include <cmath>
#  include <map>
#  include <string>
#  include <unordered_map>

namespace MetricFlowX
{
  using namespace dealii;

  namespace
  {
    void
    check(const PetscErrorCode ierr, const char *what)
    {
      AssertThrow(ierr == 0,
                  ExcMessage(std::string("JunctionHeadReduction: ") + what +
                             " failed (PETSc error " + std::to_string(ierr) +
                             ")."));
    }

    // LU with partial pivoting of a row-equilibrated row-major block, as in
    // CondensedJacobian.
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
      std::vector<double> column_max(n, 0.0);
      for (unsigned int c = 0; c < n; ++c)
        for (unsigned int r = 0; r < n; ++r)
          column_max[c] = std::max(column_max[c], std::abs(a[r * n + c]));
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

    // Write owned entries of a ghosted vector, then import the ghosts.
    template <typename Function>
    void
    fill_and_update(PETScWrappers::MPI::Vector &vector, const Function &fill)
    {
      {
        OwnedWriteAccess<PETScWrappers::MPI::Vector> write(vector);
        fill(write);
      }
      vector.update_ghost_values();
    }
  } // namespace

  JunctionHeadReduction::JunctionHeadReduction(
    MPI_Comm                     communicator,
    const PetscInt               reduced_begin,
    const PetscInt               n_local,
    const PetscInt               n_reduced,
    const std::vector<Vessel>   &vessels,
    const std::vector<Junction> &junctions_in,
    const std::vector<PetscInt> &relevant)
    : communicator(communicator)
    , reduced_begin(reduced_begin)
    , n_local(n_local)
    , n_reduced(n_reduced)
    , junctions(junctions_in)
    , vessels(vessels)
  {
    const unsigned int n_ranks = Utilities::MPI::n_mpi_processes(communicator);
    {
      const auto begins =
        Utilities::MPI::all_gather(communicator,
                                   static_cast<long long>(reduced_begin));
      range_begin.assign(begins.begin(), begins.end());
      range_begin.push_back(n_reduced);
    }
    const auto owner = [&](const PetscInt p) {
      return static_cast<unsigned int>(
        std::upper_bound(range_begin.begin(), range_begin.end() - 1, p) -
        range_begin.begin() - 1);
    };

    owned_set = IndexSet(n_reduced);
    owned_set.add_range(reduced_begin, reduced_begin + n_local);

    // ---- Branch lookup and the structure of the owned vessels
    bool local_ok = true;
    std::unordered_map<PetscInt, std::pair<unsigned int, unsigned int>> branch;
    for (unsigned int j = 0; j < junctions.size(); ++j)
      {
        if (junctions[j].a.size() < 2)
          local_ok = false;
        for (unsigned int i = 0; i < junctions[j].a.size(); ++i)
          branch[junctions[j].a[i]] = {j, i};
      }

    std::vector<PetscInt> needed;
    systems.resize(vessels.size());
    for (std::size_t v = 0; v < vessels.size(); ++v)
      {
        auto &s = systems[v];
        for (unsigned int f = 0; f < 2; ++f)
          {
            s.unknowns.push_back(vessels[v].traces[f].first);
            s.unknowns.push_back(vessels[v].traces[f].second);
            const auto it = branch.find(vessels[v].traces[f].first);
            if (it == branch.end())
              {
                s.junction[f] = -1;
                if (vessels[v].kind[f] != FaceKind::boundary)
                  local_ok = false;
                continue;
              }
            const auto [j, i] = it->second;
            s.junction[f]     = j;
            s.branch[f]       = i;
            const auto &J     = junctions[j];
            const auto  K     = J.a.size();
            if (K < 2)
              continue;
            const PetscInt compatibility = (i == 0) ? J.u[K - 1] : J.a[i];
            const PetscInt head          = (i == 0) ? J.u[0] : J.u[i - 1];
            for (const auto row : {compatibility, head})
              if (!owned(row))
                needed.push_back(row);
          }
        if (vessels[v].capacitor >= 0)
          s.unknowns.push_back(vessels[v].capacitor);
      }
    structure_supported =
      Utilities::MPI::min(static_cast<int>(local_ok), communicator) != 0;
    if (!structure_supported)
      return;

    // ---- Rows of S needed from other ranks
    std::sort(needed.begin(), needed.end());
    needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
    needed_rows = needed;
    {
      std::map<unsigned int, std::vector<long long>> requests;
      for (const auto row : needed_rows)
        requests[owner(row)].push_back(row);
      const auto received =
        Utilities::MPI::some_to_some(communicator, requests);
      rows_to_send.assign(n_ranks, {});
      for (const auto &[rank, rows] : received)
        rows_to_send[rank].assign(rows.begin(), rows.end());
    }
    ghost_rows = IndexSet(n_reduced);
    for (const auto row : needed_rows)
      ghost_rows.add_index(row);
    ghost_rows.compress();
    rhs.reinit(owned_set, ghost_rows, communicator);

    ghost_relevant = IndexSet(n_reduced);
    for (const auto p : relevant)
      if (!owned(p))
        ghost_relevant.add_index(p);
    ghost_relevant.compress();
    for (auto *vector : {&local_solution, &coupling0, &coupling1, &end0, &end1})
      vector->reinit(owned_set, ghost_relevant, communicator);

    // ---- Junction numbering: owned by the rank owning the mass row a_0.
    for (unsigned int j = 0; j < junctions.size(); ++j)
      if (owned(junctions[j].a[0]))
        owned_junctions.push_back(j);
    n_junctions_local = owned_junctions.size();
    junction_begin    = 0;
    MPI_Exscan(
      &n_junctions_local, &junction_begin, 1, MPIU_INT, MPI_SUM, communicator);
    if (Utilities::MPI::this_mpi_process(communicator) == 0)
      junction_begin = 0;
    n_junctions_global = Utilities::MPI::sum(n_junctions_local, communicator);
    {
      IndexSet a0_ghosts(n_reduced);
      for (const auto &J : junctions)
        if (!owned(J.a[0]))
          a0_ghosts.add_index(J.a[0]);
      a0_ghosts.compress();
      GhostedVector numbers(owned_set, a0_ghosts, communicator);
      fill_and_update(numbers, [&](auto &write) {
        for (PetscInt k = 0; k < n_junctions_local; ++k)
          write.set(junctions[owned_junctions[k]].a[0],
                    static_cast<double>(junction_begin + k));
      });
      const GhostedReadAccess<GhostedVector> read(numbers);
      junction_number.resize(junctions.size());
      for (unsigned int j = 0; j < junctions.size(); ++j)
        junction_number[j] = static_cast<PetscInt>(read(junctions[j].a[0]));
    }

    // Junction numbers at the two ends, stored at every unknown of a vessel.
    const auto end_number = [&](const VesselSystem &s, const unsigned int f) {
      return s.junction[f] < 0 ?
               -1.0 :
               static_cast<double>(junction_number[s.junction[f]]);
    };
    fill_and_update(end0, [&](auto &write) {
      for (const auto &s : systems)
        for (const auto p : s.unknowns)
          write.set(p, end_number(s, 0));
    });
    fill_and_update(end1, [&](auto &write) {
      for (const auto &s : systems)
        for (const auto p : s.unknowns)
          write.set(p, end_number(s, 1));
    });

    junction_owned_set = IndexSet(n_junctions_global);
    junction_owned_set.add_range(junction_begin,
                                 junction_begin + n_junctions_local);
    junction_ghosts = IndexSet(n_junctions_global);
    for (const auto &s : systems)
      for (unsigned int f = 0; f < 2; ++f)
        if (s.junction[f] >= 0 &&
            !junction_owned_set.is_element(junction_number[s.junction[f]]))
          junction_ghosts.add_index(junction_number[s.junction[f]]);
    junction_ghosts.compress();
    heads.reinit(junction_owned_set, junction_ghosts, communicator);

    check(
      VecCreateMPI(communicator, n_junctions_local, n_junctions_global, &k_rhs),
      "VecCreateMPI");
    check(VecDuplicate(k_rhs, &k_result), "VecDuplicate");
  }

  JunctionHeadReduction::~JunctionHeadReduction()
  {
    destroy_petsc_objects();
    if (k_rhs)
      VecDestroy(&k_rhs);
    if (k_result)
      VecDestroy(&k_result);
  }

  void
  JunctionHeadReduction::destroy_petsc_objects()
  {
    if (ksp)
      KSPDestroy(&ksp);
    if (matrix)
      MatDestroy(&matrix);
    ksp    = nullptr;
    matrix = nullptr;
  }

  const std::vector<std::pair<PetscInt, double>> *
  JunctionHeadReduction::find_row(
    const PetscInt                                               row,
    const std::vector<std::vector<std::pair<PetscInt, double>>> &rows) const
  {
    if (owned(row))
      return &rows[row - reduced_begin];
    const auto it =
      std::lower_bound(needed_rows.begin(), needed_rows.end(), row);
    Assert(it != needed_rows.end() && *it == row, ExcInternalError());
    return &remote_rows[it - needed_rows.begin()];
  }

  void
  JunctionHeadReduction::exchange_rows(
    const std::vector<std::vector<std::pair<PetscInt, double>>> &rows)
  {
    // Encoding per row: row, n, then n (column, value) pairs, as doubles
    // (exact for indices below 2^53).
    std::map<unsigned int, std::vector<double>> messages;
    for (unsigned int rank = 0; rank < rows_to_send.size(); ++rank)
      for (const auto row : rows_to_send[rank])
        {
          auto       &message = messages[rank];
          const auto &entries = rows[row - reduced_begin];
          message.push_back(row);
          message.push_back(entries.size());
          for (const auto &[column, value] : entries)
            {
              message.push_back(column);
              message.push_back(value);
            }
        }
    const auto received = Utilities::MPI::some_to_some(communicator, messages);
    remote_rows.assign(needed_rows.size(), {});
    for (const auto &[rank, message] : received)
      {
        (void)rank;
        for (std::size_t e = 0; e < message.size();)
          {
            const auto row = static_cast<PetscInt>(message[e]);
            const auto n   = static_cast<std::size_t>(message[e + 1]);
            const auto it =
              std::lower_bound(needed_rows.begin(), needed_rows.end(), row);
            AssertThrow(it != needed_rows.end() && *it == row,
                        ExcInternalError());
            auto &entries = remote_rows[it - needed_rows.begin()];
            for (std::size_t c = 0; c < n; ++c)
              entries.emplace_back(static_cast<PetscInt>(
                                     message[e + 2 + 2 * c]),
                                   message[e + 3 + 2 * c]);
            e += 2 + 2 * n;
          }
      }
  }

  bool
  JunctionHeadReduction::setup(
    const std::vector<std::vector<std::pair<PetscInt, double>>> &rows)
  {
    AssertThrow(structure_supported, ExcInternalError());
    exchange_rows(rows);

    // ---- Vessel systems A_v t = f + E dH, P_v = A_v^{-1} E_v
    bool ok = true;
    {
      OwnedWriteAccess<GhostedVector> write0(coupling0);
      OwnedWriteAccess<GhostedVector> write1(coupling1);
      std::vector<double>             e;
      for (auto &s : systems)
        {
          const unsigned int n = s.unknowns.size();
          s.lu.assign(n * n, 0.0);
          s.rhs_row.clear();
          s.head_equation = {};
          unsigned int eq = 0;

          const auto local_index = [&](const PetscInt p) {
            for (unsigned int k = 0; k < n; ++k)
              if (s.unknowns[k] == p)
                return static_cast<int>(k);
            return -1;
          };
          // Add a whole row as the next equation; it must not leave the
          // vessel.
          const auto add_equation =
            [&](const std::vector<std::pair<PetscInt, double>> &row,
                const PetscInt                                  rhs_row) {
              if (eq < n)
                for (const auto &[column, value] : row)
                  {
                    const int k = local_index(column);
                    if (k >= 0)
                      s.lu[eq * n + k] += value;
                    else if (value != 0.0)
                      ok = false;
                  }
              s.rhs_row.push_back(rhs_row);
              ++eq;
            };

          for (unsigned int f = 0; f < 2; ++f)
            {
              const auto [a, u] =
                std::pair{s.unknowns[2 * f], s.unknowns[2 * f + 1]};
              if (s.junction[f] < 0)
                {
                  add_equation(*find_row(a, rows), a);
                  add_equation(*find_row(u, rows), u);
                  continue;
                }
              const auto        &J             = junctions[s.junction[f]];
              const unsigned int i             = s.branch[f];
              const auto         K             = J.a.size();
              const PetscInt     compatibility = (i == 0) ? J.u[K - 1] : J.a[i];
              const PetscInt     head          = (i == 0) ? J.u[0] : J.u[i - 1];
              add_equation(*find_row(compatibility, rows), compatibility);

              // Head row: h_0 . t_0 + c_i . t_i. Branch i >= 1 keeps c_i
              // (dH enters with -1), branch 0 keeps h_0 (dH with +1).
              const PetscInt other_a = (i == 0) ? J.a[1] : J.a[0];
              const PetscInt other_u = (i == 0) ? J.u[1] : J.u[0];
              if (eq < n)
                for (const auto &[column, value] : *find_row(head, rows))
                  {
                    if (column == a)
                      s.lu[eq * n + 2 * f] += value;
                    else if (column == u)
                      s.lu[eq * n + 2 * f + 1] += value;
                    else if (column != other_a && column != other_u &&
                             value != 0.0)
                      ok = false;
                  }
              s.rhs_row.push_back(i == 0 ? -1 : head);
              s.head_equation[f] = {eq, i == 0 ? 1.0 : -1.0};
              ++eq;
            }
          if (vessels[&s - systems.data()].capacitor >= 0)
            {
              const auto pc = vessels[&s - systems.data()].capacitor;
              add_equation(*find_row(pc, rows), pc);
            }
          if (eq != n)
            ok = false;
          if (!ok)
            break;

          s.pivots.resize(n);
          s.row_scale.resize(n);
          if (!factorize(s.lu.data(), s.pivots.data(), s.row_scale.data(), n))
            {
              ok = false;
              break;
            }
          s.p0.assign(n, 0.0);
          s.p1.assign(n, 0.0);
          for (unsigned int f = 0; f < 2; ++f)
            if (s.junction[f] >= 0)
              {
                auto &p                     = (f == 0) ? s.p0 : s.p1;
                p[s.head_equation[f].first] = s.head_equation[f].second;
                lu_solve(s.lu.data(),
                         s.pivots.data(),
                         s.row_scale.data(),
                         p.data(),
                         n);
              }
          for (unsigned int k = 0; k < n; ++k)
            {
              write0.set(s.unknowns[k], s.p0[k]);
              write1.set(s.unknowns[k], s.p1[k]);
            }
        }
    }
    if (Utilities::MPI::min(static_cast<int>(ok), communicator) == 0)
      return false;
    coupling0.update_ghost_values();
    coupling1.update_ghost_values();

    // ---- Junction rows: mass row with t = y + P0 dH(end 0) + P1 dH(end 1)
    std::vector<std::vector<std::pair<PetscInt, double>>> k_rows(
      n_junctions_local);
    mass_start.assign(1, 0);
    mass_column.clear();
    mass_value.clear();
    {
      const GhostedReadAccess<GhostedVector> e0(end0), e1(end1), p0(coupling0),
        p1(coupling1);
      for (PetscInt k = 0; k < n_junctions_local; ++k)
        {
          const auto &J   = junctions[owned_junctions[k]];
          auto       &row = k_rows[k];
          for (const auto &[column, value] : rows[J.a[0] - reduced_begin])
            {
              if (value == 0.0)
                continue;
              if (!owned(column) && !ghost_relevant.is_element(column))
                {
                  ok = false;
                  continue;
                }
              mass_column.push_back(column);
              mass_value.push_back(value);
              const double end_0 = e0(column), end_1 = e1(column);
              if (end_0 >= 0)
                row.emplace_back(static_cast<PetscInt>(end_0),
                                 value * p0(column));
              if (end_1 >= 0)
                row.emplace_back(static_cast<PetscInt>(end_1),
                                 value * p1(column));
            }
          mass_start.push_back(mass_column.size());
          std::sort(row.begin(), row.end(), [](const auto &x, const auto &y) {
            return x.first < y.first;
          });
          std::size_t out = 0;
          for (std::size_t e = 0; e < row.size(); ++e)
            if (out > 0 && row[out - 1].first == row[e].first)
              row[out - 1].second += row[e].second;
            else
              row[out++] = row[e];
          row.resize(out);
        }
    }
    if (Utilities::MPI::min(static_cast<int>(ok), communicator) == 0)
      return false;
    if (n_junctions_global == 0)
      return true;

    // ---- Pattern reuse as in CondensedJacobian, then factorize.
    bool fits = matrix != nullptr;
    if (fits)
      for (PetscInt k = 0; k < n_junctions_local && fits; ++k)
        {
          const PetscInt *begin = pattern_column.data() + pattern_start[k];
          const PetscInt *end   = pattern_column.data() + pattern_start[k + 1];
          for (const auto &entry : k_rows[k])
            {
              begin = std::lower_bound(begin, end, entry.first);
              if (begin == end || *begin != entry.first)
                {
                  fits = false;
                  break;
                }
            }
        }
    fits = Utilities::MPI::min(static_cast<int>(fits), communicator) != 0;
    build_matrix(k_rows, !fits);
    check(KSPSetOperators(ksp, matrix, matrix), "KSPSetOperators");
    check(KSPSetUp(ksp), "KSPSetUp (MUMPS factorization of the junctions)");
    PC pc;
    check(KSPGetPC(ksp, &pc), "KSPGetPC");
    PCFailedReason reason;
    check(PCGetFailedReason(pc, &reason), "PCGetFailedReason");
    AssertThrow(reason == PC_NOERROR,
                ExcMessage("JunctionHeadReduction: MUMPS failed to factorize "
                           "the junction system."));
    return true;
  }

  void
  JunctionHeadReduction::build_matrix(
    const std::vector<std::vector<std::pair<PetscInt, double>>> &k_rows,
    const bool                                                   rebuild)
  {
    if (rebuild)
      {
        std::vector<unsigned int> start(1, 0);
        std::vector<PetscInt>     columns;
        for (std::size_t k = 0; k < k_rows.size(); ++k)
          {
            const std::size_t first = columns.size();
            if (!pattern_start.empty())
              columns.insert(columns.end(),
                             pattern_column.begin() + pattern_start[k],
                             pattern_column.begin() + pattern_start[k + 1]);
            for (const auto &entry : k_rows[k])
              columns.push_back(entry.first);
            // MUMPS needs the diagonal even where it is numerically zero.
            columns.push_back(junction_begin + k);
            std::sort(columns.begin() + first, columns.end());
            columns.erase(std::unique(columns.begin() + first, columns.end()),
                          columns.end());
            start.push_back(columns.size());
          }
        pattern_start.swap(start);
        pattern_column.swap(columns);

        destroy_petsc_objects();
        std::vector<PetscInt> diagonal(k_rows.size()),
          off_diagonal(k_rows.size());
        const PetscInt last = junction_begin + n_junctions_local;
        for (std::size_t k = 0; k < k_rows.size(); ++k)
          for (unsigned int e = pattern_start[k]; e < pattern_start[k + 1]; ++e)
            ++((pattern_column[e] >= junction_begin &&
                pattern_column[e] < last) ?
                 diagonal[k] :
                 off_diagonal[k]);
        check(MatCreateAIJ(communicator,
                           n_junctions_local,
                           n_junctions_local,
                           n_junctions_global,
                           n_junctions_global,
                           0,
                           diagonal.data(),
                           0,
                           off_diagonal.data(),
                           &matrix),
              "MatCreateAIJ");
        check(MatSetOption(matrix, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE),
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

    std::vector<PetscScalar> values;
    for (std::size_t k = 0; k < k_rows.size(); ++k)
      {
        const PetscInt  row   = junction_begin + k;
        const PetscInt  count = pattern_start[k + 1] - pattern_start[k];
        const PetscInt *cols  = pattern_column.data() + pattern_start[k];
        values.assign(count, 0.0);
        std::size_t e = 0;
        for (const auto &[col, value] : k_rows[k])
          {
            while (cols[e] != col)
              ++e;
            values[e] = value;
          }
        check(MatSetValues(
                matrix, 1, &row, count, cols, values.data(), INSERT_VALUES),
              "MatSetValues");
      }
    check(MatAssemblyBegin(matrix, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin");
    check(MatAssemblyEnd(matrix, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");
  }

  void
  JunctionHeadReduction::solve(const double *b, double *x)
  {
    // Right-hand sides of the vessel equations, including rows owned
    // elsewhere.
    fill_and_update(rhs, [&](auto &write) {
      for (PetscInt k = 0; k < n_local; ++k)
        write.set(reduced_begin + k, b[k]);
    });

    // y_v = A_v^{-1} f_v
    std::vector<double> y;
    {
      const GhostedReadAccess<GhostedVector> f(rhs);
      OwnedWriteAccess<GhostedVector>        write(local_solution);
      for (auto &s : systems)
        {
          const unsigned int n = s.unknowns.size();
          y.resize(n);
          for (unsigned int k = 0; k < n; ++k)
            y[k] = s.rhs_row[k] >= 0 ? f(s.rhs_row[k]) : 0.0;
          lu_solve(
            s.lu.data(), s.pivots.data(), s.row_scale.data(), y.data(), n);
          for (unsigned int k = 0; k < n; ++k)
            {
              write.set(s.unknowns[k], y[k]);
              x[s.unknowns[k] - reduced_begin] = y[k];
            }
        }
    }
    if (n_junctions_global == 0)
      return;
    local_solution.update_ghost_values();

    // Junction system K dH = b_mass - m . y
    {
      const GhostedReadAccess<GhostedVector> y_all(local_solution);
      PetscScalar                           *k_b;
      check(VecGetArray(k_rhs, &k_b), "VecGetArray");
      for (PetscInt k = 0; k < n_junctions_local; ++k)
        {
          double value = b[junctions[owned_junctions[k]].a[0] - reduced_begin];
          for (unsigned int e = mass_start[k]; e < mass_start[k + 1]; ++e)
            value -= mass_value[e] * y_all(mass_column[e]);
          k_b[k] = value;
        }
      check(VecRestoreArray(k_rhs, &k_b), "VecRestoreArray");
    }
    check(KSPSolve(ksp, k_rhs, k_result), "KSPSolve (junction system)");
    {
      const PetscScalar *h;
      check(VecGetArrayRead(k_result, &h), "VecGetArrayRead");
      fill_and_update(heads, [&](auto &write) {
        for (PetscInt k = 0; k < n_junctions_local; ++k)
          write.set(junction_begin + k, h[k]);
      });
      check(VecRestoreArrayRead(k_result, &h), "VecRestoreArrayRead");
    }

    // t_v = y_v + P0 dH(end 0) + P1 dH(end 1)
    const GhostedReadAccess<GhostedVector> dH(heads);
    for (const auto &s : systems)
      {
        const double h0 =
          s.junction[0] >= 0 ? dH(junction_number[s.junction[0]]) : 0.0;
        const double h1 =
          s.junction[1] >= 0 ? dH(junction_number[s.junction[1]]) : 0.0;
        for (unsigned int k = 0; k < s.unknowns.size(); ++k)
          x[s.unknowns[k] - reduced_begin] += s.p0[k] * h0 + s.p1[k] * h1;
      }
  }
} // namespace MetricFlowX

#endif
