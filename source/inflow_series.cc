#include <metric_flow_x/inflow_series.h>

#include <locale>
#include <set>
#include <sstream>

#include "io/table_input.h"

namespace MetricFlowX
{
  void
  InflowSeries::read(const std::string &filename, const double period)
  {
    read(filename, "flow_m3_s", period);
  }

  void
  InflowSeries::read(const std::string &filename,
                     const std::string &value_column,
                     const double       period)
  {
    if (value_column.empty() || value_column == "time_s")
      throw std::invalid_argument("CSV value column must differ from time_s");
    samples.clear();
    periodicity = period;
    if (!std::isfinite(period) || period < 0.)
      throw std::invalid_argument(
        "Inflow period must be finite and nonnegative");

    rapidcsv::SeparatorParams separators(',', true);
    separators.mQuotedLinebreaks = true;
    const auto csv =
      internal::read_table(filename,
                           {{"time_s", internal::TableColumn::Type::real},
                            {value_column, internal::TableColumn::Type::real}},
                           separators,
                           /*require_csv_file=*/true);
    const auto               columns = csv.GetColumnNames();
    std::set<std::string>    names;
    for (const auto &name : columns)
      if (name.empty() || !names.insert(name).second)
        throw std::invalid_argument(
          "Inflow CSV column names must be nonempty and unique");
    if (csv.GetColumnIdx("time_s") < 0 || csv.GetColumnIdx(value_column) < 0)
      throw std::invalid_argument("CSV requires time_s and " + value_column +
                                  " columns");

    const auto parse_value = [](const std::string &text, double &value) {
      std::istringstream field(text);
      field.imbue(std::locale::classic());
      if (!(field >> value) || !std::isfinite(value) ||
          (field >> std::ws && !field.eof()))
        throw std::invalid_argument("Invalid inflow CSV numeric value: " +
                                    text);
    };
    samples.reserve(csv.GetRowCount());
    for (std::size_t row = 0; row < csv.GetRowCount(); ++row)
      {
        if (csv.GetRow<std::string>(row).size() != columns.size())
          throw std::invalid_argument("Malformed inflow CSV row " +
                                      std::to_string(row + 2));
        const double time = csv.GetCell<double>("time_s", row, parse_value);
        const double flow = csv.GetCell<double>(value_column, row, parse_value);
        if (!samples.empty() && time <= samples.back().first)
          throw std::invalid_argument(
            "Inflow CSV times must be strictly increasing");
        samples.emplace_back(time, flow);
      }
    if (samples.size() < 2)
      throw std::invalid_argument("Inflow CSV requires at least two samples");
    if (!std::isfinite(samples.back().first - samples.front().first))
      throw std::invalid_argument("Inflow time span must be representable");
    if (period > 0. &&
        (std::abs(samples.back().first - samples.front().first - period) >
           1e-10 * period ||
         std::abs(samples.front().second - samples.back().second) >
           1e-14 + 1e-8 * std::abs(samples.front().second)))
      throw std::invalid_argument(
        "Periodic inflow must span one closed period");
  }
} // namespace MetricFlowX
