#include <deal.II/base/mpi.h>

#include <metric_flow_x/blood_flow_system.h>

#include <filesystem>

#include "rapidcsv.h"
#include "tests.h"

using namespace dealii;
using namespace MetricFlowX;

void
test()
{
  const auto        rank  = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const std::string dir   = "csv_output";
  const std::string label = "right, \"iliac\"\nterminal";
  if (rank == 0)
    {
      std::filesystem::remove_all(dir);
      std::filesystem::create_directories(dir);
      rapidcsv::Document csv;
      csv.SetColumnName(0, "boundary_id");
      csv.SetColumnName(1, "label");
      csv.SetCell(0, 0, 2);
      csv.SetCell(1, 0, label);
      csv.Save(dir + "/input.csv");
    }
  MPI_Barrier(MPI_COMM_WORLD);
  BloodFlowSystem<1, 3> flow;
  flow.initialize_params(PRM_DIR "constant.prm");
  flow.vtk_file_path = std::string(METRIC_FLOW_X_SOURCE_DIR) +
                       "/notebooks/bifurcation_network.vtk";
  flow.terminal_parameter_source    = "Parameters";
  flow.terminal_parameters_csv_file = dir + "/input.csv";
  flow.default_terminal_r1          = 2e7;
  flow.default_terminal_r2          = 3e7;
  flow.default_terminal_c           = 0;
  flow.default_terminal_p_out       = 321;
  flow.output_directory             = dir;
  flow.output_terminal_csv_file     = "terminals.csv";
  flow.n_global_refinements         = 2;
  flow.setup();
  auto y = flow.make_state();
  flow.initialize_state(y, 0.0);
  auto ydot = flow.make_state();
  ydot      = y;
  flow.open_output_files();
  flow.write_output_step(0.0, y, &ydot);
  flow.write_output_step(0.125, y, &ydot);
  auto pressure = flow.make_state();
  flow.compute_pressure(y, pressure);
  flow.output_results(y, pressure, 0);
  flow.close_csv_files();
  flow.mass_log.close();
  // The statistics writer must handle both an existing empty file and append.
  if (rank == 0)
    std::ofstream(dir + "/ida_statistics.csv");
  MPI_Barrier(MPI_COMM_WORLD);
  SUNDIALS::IDA<VectorType> ida(flow.ida_parameters, MPI_COMM_WORLD);
  flow.write_ida_statistics(ida, 1.2345678901234567);
  flow.write_ida_statistics(ida, 2.0);
  {
    TimerOutput::Scope timer(flow.computing_timer, "quoted, \"section\"\nname");
  }
  flow.write_scaling_timings();
  flow.write_scaling_timings();
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0)
    {
      rapidcsv::SeparatorParams separators;
      separators.mQuotedLinebreaks = true;
      const auto read              = [&](const std::string &name) {
        return rapidcsv::Document(dir + "/" + name,
                                  rapidcsv::LabelParams(),
                                  separators);
      };
      // Locate the parallel record without assuming deal.II's filename suffix.
      bool visualization_has_vessel_id = false;
      for (const auto &entry : std::filesystem::directory_iterator(dir))
        if (entry.path().extension() == ".pvtu")
          {
            std::ifstream     input(entry.path());
            const std::string text((std::istreambuf_iterator<char>(input)), {});
            visualization_has_vessel_id =
              text.find("Name=\"vessel_id\"") != std::string::npos;
          }
      AssertThrow(visualization_has_vessel_id, ExcInternalError());
      const auto traces = read("terminals.csv");
      AssertThrow(traces.GetRowCount() == 6, ExcInternalError());
      for (unsigned int row = 0; row < 6; ++row)
        AssertThrow(
          traces.GetCell<unsigned int>("boundary_id", row) == row % 3 &&
            traces.GetCell<double>("time_s", row) == (row < 3 ? 0. : .125),
          ExcMessage(
            "Bifurcation terminal snapshots must be ordered and complete."));
      const auto terminals = read("network_terminals.csv");
      AssertThrow(terminals.GetRowCount() == 2, ExcInternalError());
      for (std::size_t row = 0; row < terminals.GetRowCount(); ++row)
        {
          const auto bid = terminals.GetCell<unsigned int>("boundary_id", row);
          const auto vid = terminals.GetCell<unsigned int>("vessel_id", row);
          const std::string expected = bid == 2 ? label : "boundary_1";
          AssertThrow(terminals.GetCell<std::string>("label", row) ==
                          expected &&
                        terminals.GetCell<double>("R1", row) == 2e7 &&
                        terminals.GetCell<double>("R2", row) == 3e7 &&
                        terminals.GetCell<double>("C", row) == 0 &&
                        terminals.GetCell<double>("P_out", row) == 321,
                      ExcInternalError());
          for (unsigned int snapshot = 0; snapshot < 2; ++snapshot)
            AssertThrow(
              traces.GetCell<std::string>("label", snapshot * 3 + bid) ==
                  expected &&
                traces.GetCell<unsigned int>("vessel_id", snapshot * 3 + bid) ==
                  vid,
              ExcMessage(
                "Consolidated traces must retain outlet labels and vessel ids."));
        }
      const auto probes = read("vessel_probes.csv");
      AssertThrow(
        probes.GetRowCount() == 2 * flow.vessel_map.size() &&
          probes.GetColumnCount() == 6,
        ExcMessage(
          "Consolidated vessel probes must contain every selected vessel once per output."));
      for (size_t row = 0; row < probes.GetRowCount(); ++row)
        {
          AssertThrow(probes.GetCell<unsigned int>("vessel_id", row) ==
                          row % flow.vessel_map.size() &&
                        probes.GetCell<double>("time_s", row) ==
                          (row < flow.vessel_map.size() ? 0. : .125),
                      ExcMessage(
                        "Vessel snapshots must be ordered by time and ID."));
          AssertThrow(probes.GetCell<double>("area_m2", row) > 0. &&
                        std::isfinite(
                          probes.GetCell<double>("pressure_Pa", row)),
                      ExcInternalError());
        }
      const auto mass = read("mass_conservation.csv");
      AssertThrow(mass.GetRowCount() == 2 && mass.GetColumnCount() == 6 &&
                    mass.GetCell<double>("t", 1) == 0.125,
                  ExcInternalError());
      const double total_volume = mass.GetCell<double>("total_volume", 0);
      const double area_rate    = mass.GetCell<double>("dVdt", 0);
      AssertThrow(std::abs(area_rate - total_volume) <=
                    1.e-12 * std::max(std::abs(total_volume), 1.e-30),
                  ExcMessage(
                    "Mass diagnostics must use the IDA area derivative."));
      const auto statistics = read("ida_statistics.csv");
      AssertThrow(statistics.GetRowCount() == 2 &&
                    statistics.GetColumnCount() == 15 &&
                    statistics.GetCell<double>("wall_time", 0) ==
                      1.2345678901234567 &&
                    statistics.GetCell<double>("wall_time", 1) == 2.0,
                  ExcInternalError());
      const auto   timings = read("scaling_timings.csv");
      unsigned int matches = 0;
      for (std::size_t row = 0; row < timings.GetRowCount(); ++row)
        if (timings.GetCell<std::string>("section", row) ==
            "quoted, \"section\"\nname")
          ++matches;
      AssertThrow(matches == 2, ExcInternalError());
      unsigned int legacy_probes = 0;
      for (const auto &entry : std::filesystem::directory_iterator(dir))
        if (entry.path().filename().string().find("HDG_IDA_Vessel_") == 0)
          ++legacy_probes;
      AssertThrow(legacy_probes == 0,
                  ExcMessage("Per-vessel probe files must not be created."));
    }

  // Reuse the same state with nested relative and absolute filenames. The
  // default-output checks above ensure existing parameter files are unchanged.
  flow.output_directory                   = dir + "/custom";
  flow.output_vessel_csv_file             = "probes/midpoints.csv";
  flow.vessel_probe_ids                   = {1};
  flow.output_terminal_csv_file           = "traces/terminals.csv";
  flow.output_network_terminals_csv_file  = "metadata/outlets.csv";
  flow.output_mass_conservation_csv_file  = "diagnostics/mass.csv";
  flow.output_ida_statistics_csv_file     = "diagnostics/statistics.csv";
  flow.output_ida_step_history_csv_file   = "diagnostics/history.csv";
  flow.output_ida_internal_steps_csv_file = "diagnostics/steps.csv";
  flow.output_scaling_timings_csv_file    = "diagnostics/timings.csv";
  flow.output_flow_regime_csv_file =
    std::filesystem::absolute(dir + "/absolute/regime.csv").string();
  flow.write_flow_regime_diagnostics = true;
  flow.open_output_files();
  flow.write_output_step(0., y);
  flow.write_output_step(.125, y);
  flow.report_flow_regime(y, .125);
  flow.finalize_output(ida, 1.);
  flow.write_scaling_timings();
  if (rank == 0)
    {
      for (const auto &name : {"traces/terminals.csv",
                               "probes/midpoints.csv",
                               "metadata/outlets.csv",
                               "diagnostics/mass.csv",
                               "diagnostics/statistics.csv",
                               "diagnostics/history.csv",
                               "diagnostics/steps.csv",
                               "diagnostics/timings.csv"})
        AssertThrow(std::filesystem::is_regular_file(flow.output_directory +
                                                     "/" + name),
                    ExcMessage(name));
      AssertThrow(std::filesystem::is_regular_file(
                    flow.output_flow_regime_csv_file),
                  ExcInternalError());
      const rapidcsv::Document selected(flow.output_directory +
                                        "/probes/midpoints.csv");
      AssertThrow(
        selected.GetRowCount() == 2 &&
          selected.GetCell<unsigned int>("vessel_id", 0) == 1 &&
          selected.GetCell<unsigned int>("vessel_id", 1) == 1,
        ExcMessage("Explicit vessel selection must exclude all other probes."));
    }

  flow.output_directory = dir + "/disabled";
  flow.output_vessel_csv_file.clear();
  // Empty filename disables probes even if the unused ID list is invalid.
  flow.vessel_probe_ids = {numbers::invalid_unsigned_int};
  flow.output_terminal_csv_file.clear();
  flow.output_network_terminals_csv_file.clear();
  flow.output_mass_conservation_csv_file.clear();
  flow.output_ida_statistics_csv_file.clear();
  flow.output_ida_step_history_csv_file.clear();
  flow.output_ida_internal_steps_csv_file.clear();
  flow.output_scaling_timings_csv_file.clear();
  flow.output_flow_regime_csv_file.clear();
  flow.open_output_files();
  flow.write_output_step(0., y);
  flow.write_output_step(.125, y);
  flow.report_flow_regime(y, .125);
  flow.finalize_output(ida, 1.);
  flow.write_scaling_timings();
  if (rank == 0)
    AssertThrow(std::filesystem::is_empty(flow.output_directory),
                ExcMessage("Disabled CSV output was written."));

  // Fail on the writer rank, then verify all ranks receive the exception.
  flow.output_network_terminals_csv_file = "blocked/outlets.csv";
  if (rank == 0)
    {
      std::filesystem::create_directories(flow.output_directory);
      std::ofstream(flow.output_directory + "/blocked");
    }
  MPI_Barrier(MPI_COMM_WORLD);
  bool rejected = false;
  try
    {
      flow.open_output_files();
    }
  catch (const std::exception &)
    {
      rejected = true;
    }
  AssertThrow(rejected, ExcMessage("CSV open failure must reach every rank."));
  deallog.depth_file(10);
  deallog << "CSV labels, escaping, append and MPI probe ownership: PASSED"
          << std::endl;
}

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  initlog();
  test();
}
