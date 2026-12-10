#ifndef METRIC_FLOW_X_TABLE_INPUT_H
#define METRIC_FLOW_X_TABLE_INPUT_H

#include <metric_flow_x/io/table_output.h>

#include "rapidcsv.h"

namespace MetricFlowX::internal
{
  // Use the existing table validation and interpretation for both formats.
  rapidcsv::Document
  read_table(
    const std::string               &filename,
    const std::vector<TableColumn>  &columns,
    const rapidcsv::SeparatorParams &separators = rapidcsv::SeparatorParams(),
    bool                             require_csv_file = false);
} // namespace MetricFlowX::internal

#endif
