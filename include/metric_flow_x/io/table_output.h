#ifndef METRIC_FLOW_X_TABLE_OUTPUT_H
#define METRIC_FLOW_X_TABLE_OUTPUT_H

#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace MetricFlowX::internal
{
  struct TableColumn
  {
    enum class Type
    {
      real,
      integer,
      text
    };

    std::string name;
    Type        type;
    bool        optional = false;
  };

  class TableOutput
  {
  public:
    TableOutput();
    ~TableOutput();

    void
    open(const std::string              &filename,
         const std::vector<TableColumn> &columns,
         bool                            append = false);

    bool
    is_open() const;

    bool
    is_hdf5() const;

    void
    write(const std::vector<std::string> &row);

    void
    flush();

    void
    close();

    std::ofstream &
    csv_stream();

  private:
    struct Hdf5Output;
    std::unique_ptr<Hdf5Output> hdf5;
    std::ofstream               csv;
  };
} // namespace MetricFlowX::internal

#endif
