#include <deal.II/base/hdf5.h>
#include <deal.II/base/mpi.h>

#include <metric_flow_x/blood_flow_system.h>
#include <metric_flow_x/inflow_series.h>
#include <metric_flow_x/io/table_output.h>

#include "tests.h"

using namespace dealii;
using namespace MetricFlowX;

void
test()
{
#ifdef DEAL_II_WITH_HDF5
  const auto comm         = MPI_COMM_WORLD;
  const auto rank         = Utilities::MPI::this_mpi_process(comm);
  using Mode              = HDF5::File::FileAccessMode;
  using Type              = MetricFlowX::internal::TableColumn::Type;
  const std::string label = "uscita destra, \"iliaca\"\nα";

  if (rank == 0)
    {
      HDF5::File input("inflow.h5", Mode::create);
      input.write_dataset("time_s", std::vector<double>{0., 0.5, 1.});
      input.write_dataset("flow_m3_s", std::vector<double>{0., 2e-6, 0.});
      std::ofstream csv("inflow.csv");
      csv << "time_s,flow_m3_s\n0,0\n0.5,2e-6\n1,0\n";

      HDF5::File invalid("invalid.h5", Mode::create);
      invalid.write_dataset("time_s", std::vector<double>{0., .5, 1.});
      invalid.write_dataset("flow_m3_s", std::vector<double>{0., 2e-6});

      MetricFlowX::internal::TableOutput                    table;
      const std::vector<MetricFlowX::internal::TableColumn> columns{
        {"boundary_id", Type::integer},
        {"R2", Type::real},
        {"label", Type::text}};
      table.open("terminals.h5", columns);
      table.write({"1", "nan", ""});
      table.close();
      table.open("terminals.h5", columns, /*append=*/true);
      table.write({"2", "40000000", label});
      table.close();

      {
        HDF5::File incompatible("incompatible.h5", Mode::create);
        incompatible.set_attribute("columns", 1);
      }
      bool incompatible_rejected = false;
      try
        {
          table.open("incompatible.h5", columns, /*append=*/true);
        }
      catch (const std::exception &error)
        {
          incompatible_rejected =
            std::string(error.what()).find("schema mismatch") !=
            std::string::npos;
        }
      AssertThrow(incompatible_rejected, ExcInternalError());

      table.open("steps.h5", {{"t", Type::real}, {"step", Type::integer}});
      for (unsigned int step = 0; step < 300; ++step)
        table.write({std::to_string(step * .125), std::to_string(step)});
      table.close();
    }
  MPI_Barrier(comm);

  InflowSeries hdf5;
  InflowSeries csv;
  hdf5.read("inflow.h5", 1.);
  csv.read("inflow.csv", 1.);
  for (const double time : {0., .25, .5, .75, 1., 1.25})
    AssertThrow(hdf5.value(time) == csv.value(time), ExcInternalError());

  bool rejected = false;
  try
    {
      hdf5.read("invalid.h5");
    }
  catch (const std::exception &error)
    {
      rejected =
        std::string(error.what()).find("length mismatch") != std::string::npos;
    }
  AssertThrow(rejected, ExcInternalError());

  BloodFlowSystem<1, 3> flow(comm);
  flow.default_terminal_r1          = 2e7;
  flow.default_terminal_r2          = 3e7;
  flow.terminal_parameters_csv_file = "terminals.h5";
  const auto terminals              = flow.read_terminal_parameters({1, 2});
  AssertThrow(terminals.at(1).R2 == 3e7 &&
                terminals.at(1).label == "boundary_1" &&
                terminals.at(2).R2 == 4e7 && terminals.at(2).label == label,
              ExcInternalError());

  if (rank == 0)
    {
      HDF5::File steps("steps.h5", Mode::open);
      AssertThrow(steps.get_attribute<std::string>("columns") == "t\nstep",
                  ExcInternalError());
      const auto times   = steps.open_dataset("t").read<std::vector<double>>();
      const auto indices = steps.open_dataset("step").read<std::vector<int>>();
      AssertThrow(times.size() == 300 && indices.size() == 300,
                  ExcInternalError());
      for (unsigned int step = 0; step < times.size(); ++step)
        AssertThrow(times[step] == step * .125 &&
                      indices[step] == static_cast<int>(step),
                    ExcInternalError());
    }
#else
  MetricFlowX::internal::TableOutput table;
  bool                               rejected = false;
  try
    {
      table.open("unavailable.h5",
                 {{"value", MetricFlowX::internal::TableColumn::Type::real}});
    }
  catch (const std::exception &error)
    {
      rejected = std::string(error.what()).find("HDF5 support in deal.II") !=
                 std::string::npos;
    }
  AssertThrow(rejected, ExcInternalError());
#endif
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    deallog << "HDF5 table format: PASSED" << std::endl;
}

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();
  test();
}
