#include <deal.II/base/config.h>

#include <deal.II/base/exceptions.h>
#include <deal.II/base/hdf5.h>

#include <metric_flow_x/io/table_output.h>

#include <cmath>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "table_input.h"

namespace MetricFlowX::internal
{
  using namespace dealii;

  namespace
  {
    bool
    is_hdf5_path(const std::string &filename)
    {
      const auto extension = std::filesystem::path(filename).extension();
      return extension == ".h5" || extension == ".hdf5";
    }

    void
    write_csv_record(std::ostream &file, const std::vector<std::string> &values)
    {
      rapidcsv::Document row("", rapidcsv::LabelParams(-1, -1));
      row.SetRow(0, values);
      row.Save(file);
      AssertThrow(file.good(), ExcMessage("Cannot write CSV record."));
    }

#ifdef DEAL_II_WITH_HDF5
    // deal.II provides the numeric transfers and metadata access. The native
    // handles cover read-only opens, extendible datasets, int64 and UTF-8 data.
    template <herr_t (*close)(hid_t)>
    class Handle
    {
    public:
      Handle(hid_t id, const std::string &operation)
        : id(id)
      {
        AssertThrow(id >= 0, ExcMessage("HDF5: " + operation));
      }

      ~Handle()
      {
        close(id);
      }

      Handle(const Handle &) = delete;
      Handle &
      operator=(const Handle &) = delete;

      operator hid_t() const
      {
        return id;
      }

    private:
      hid_t id;
    };

    void
    check(const herr_t result, const std::string &operation)
    {
      AssertThrow(result >= 0, ExcMessage("HDF5: " + operation));
    }

    bool
    has_column(const hid_t file, const std::string &name)
    {
      const auto exists = H5Lexists(file, name.c_str(), H5P_DEFAULT);
      check(exists, "cannot inspect column " + name);
      return exists > 0;
    }

    class TableFile : public HDF5::Group
    {
    public:
      enum class Mode
      {
        read,
        append,
        create
      };

      TableFile(const std::string &filename, const Mode mode)
        : Group(filename, false)
      {
        hid_t       handle = -1;
        std::string reason;
        H5E_BEGIN_TRY
        {
          if (mode == Mode::create)
            handle = H5Fcreate(filename.c_str(),
                               H5F_ACC_TRUNC,
                               H5P_DEFAULT,
                               H5P_DEFAULT);
          else
            handle = H5Fopen(filename.c_str(),
                             mode == Mode::read ? H5F_ACC_RDONLY : H5F_ACC_RDWR,
                             H5P_DEFAULT);
          if (handle < 0)
            H5Ewalk2(
              H5E_DEFAULT,
              H5E_WALK_UPWARD,
              [](unsigned int,
                 const H5E_error2_t *error,
                 void               *target) -> herr_t {
                try
                  {
                    if (error->desc != nullptr)
                      *static_cast<std::string *>(target) = error->desc;
                  }
                catch (...)
                  {
                    return -1;
                  }
                return 1;
              },
              &reason);
        }
        H5E_END_TRY;
        AssertThrow(handle >= 0,
                    ExcMessage("Cannot open HDF5 file " + filename +
                               (reason.empty() ? "" : " (" + reason + ")")));
        hdf5_reference =
          std::shared_ptr<hid_t>(new hid_t(handle), [](hid_t *value) {
            if (*value >= 0)
              H5Fclose(*value);
            delete value;
          });
      }

      hid_t
      id() const
      {
        return *hdf5_reference;
      }

      void
      close()
      {
        check(H5Fclose(id()), "cannot close " + get_name());
        *hdf5_reference = -1;
      }
    };

    // The deal.II dataset destructor aborts during exception unwinding in MPI
    // builds, even for serial HDF5 handles. Close before propagating errors.
    template <typename Action>
    void
    with_dataset(const TableFile   &file,
                 const std::string &name,
                 const Action      &action)
    {
      std::exception_ptr error;
      bool               transfer_failed = false;
      // Some deal.II releases check transfer status only in Debug.
      H5E_auto2_t previous_handler = nullptr;
      void       *previous_data    = nullptr;
      check(H5Eget_auto2(H5E_DEFAULT, &previous_handler, &previous_data),
            "cannot inspect the error handler");
      check(H5Eset_auto2(
              H5E_DEFAULT,
              [](hid_t, void *flag) -> herr_t {
                *static_cast<bool *>(flag) = true;
                return 0;
              },
              &transfer_failed),
            "cannot install the error handler");
      try
        {
          auto dataset = file.open_dataset(name);
          try
            {
              action(dataset);
            }
          catch (...)
            {
              error = std::current_exception();
            }
        }
      catch (...)
        {
          error = std::current_exception();
        }
      // Restore the thread's handler before propagating a transfer error.
      const auto restored =
        H5Eset_auto2(H5E_DEFAULT, previous_handler, previous_data);
      check(restored, "cannot restore the error handler");
      AssertThrow(!transfer_failed,
                  ExcMessage("HDF5 transfer failed for " + name + " in " +
                             file.get_name()));
      if (error)
        std::rethrow_exception(error);
    }

    Handle<H5Dclose>
    open_column(const hid_t file, const std::string &name)
    {
      return {H5Dopen2(file, name.c_str(), H5P_DEFAULT),
              "cannot open column " + name};
    }

    hsize_t
    column_size(const hid_t dataset, const std::string &name)
    {
      const Handle<H5Sclose> space(H5Dget_space(dataset),
                                   "cannot open dataspace");
      AssertThrow(H5Sget_simple_extent_ndims(space) == 1,
                  ExcMessage("HDF5 column " + name +
                             " must be one-dimensional"));
      hsize_t size = 0;
      check(H5Sget_simple_extent_dims(space, &size, nullptr),
            "cannot read dimensions of " + name);
      return size;
    }

    void
    set_string_type(const hid_t type)
    {
      check(H5Tset_size(type, H5T_VARIABLE), "cannot set variable string size");
      check(H5Tset_cset(type, H5T_CSET_UTF8), "cannot set UTF-8 encoding");
    }

    hid_t
    column_type(const TableColumn::Type type, const hid_t string_type)
    {
      switch (type)
        {
          case TableColumn::Type::real:
            return H5T_IEEE_F64LE;
          case TableColumn::Type::integer:
            return H5T_STD_I64LE;
          case TableColumn::Type::text:
            return string_type;
        }
      AssertThrow(false, ExcNotImplemented());
      return -1;
    }

    std::vector<std::string>
    read_labels(const hid_t dataset, const hid_t type, const hsize_t size)
    {
      AssertThrow(H5Tget_class(type) == H5T_STRING,
                  ExcMessage("HDF5 label column must contain strings"));
      std::vector<std::string> labels(size);
      if (size == 0)
        return labels;
      if (H5Tis_variable_str(type) > 0)
        {
          std::vector<char *>    values(size, nullptr);
          const Handle<H5Sclose> space(H5Dget_space(dataset),
                                       "cannot open label dataspace");
          check(H5Dread(
                  dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()),
                "cannot read labels");
          try
            {
              for (std::size_t row = 0; row < size; ++row)
                if (values[row] != nullptr)
                  labels[row] = values[row];
            }
          catch (...)
            {
              H5Dvlen_reclaim(type, space, H5P_DEFAULT, values.data());
              throw;
            }
          check(H5Dvlen_reclaim(type, space, H5P_DEFAULT, values.data()),
                "cannot release labels");
        }
      else
        {
          const auto width = H5Tget_size(type);
          AssertThrow(width > 0 &&
                        size <= std::vector<char>().max_size() / width,
                      ExcMessage("Invalid HDF5 label width"));
          std::vector<char> values(size * width);
          check(H5Dread(
                  dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()),
                "cannot read labels");
          for (std::size_t row = 0; row < size; ++row)
            {
              labels[row].assign(values.data() + row * width, width);
              if (H5Tget_strpad(type) == H5T_STR_SPACEPAD)
                labels[row].erase(labels[row].find_last_not_of(' ') + 1);
              else
                labels[row].resize(
                  std::char_traits<char>::length(labels[row].c_str()));
            }
        }
      return labels;
    }

    std::string
    format_number(const double value)
    {
      std::ostringstream stream;
      stream.imbue(std::locale::classic());
      stream << std::setprecision(std::numeric_limits<double>::max_digits10)
             << value;
      return stream.str();
    }
#endif
  } // namespace

  rapidcsv::Document
  read_table(const std::string               &filename,
             const std::vector<TableColumn>  &columns,
             const rapidcsv::SeparatorParams &separators,
             const bool                       require_csv_file)
  {
    if (!is_hdf5_path(filename))
      {
        if (!require_csv_file)
          return rapidcsv::Document(filename,
                                    rapidcsv::LabelParams(),
                                    separators);
        std::ifstream input(filename);
        if (!input)
          throw std::invalid_argument("Cannot read inflow CSV: " + filename);
        return rapidcsv::Document(input, rapidcsv::LabelParams(), separators);
      }
#ifdef DEAL_II_WITH_HDF5
    TableFile                file(filename, TableFile::Mode::read);
    rapidcsv::Document       table;
    std::vector<TableColumn> present;
    for (const auto &column : columns)
      if (has_column(file.id(), column.name))
        {
          table.SetColumnName(present.size(), column.name);
          present.push_back(column);
        }
      else
        AssertThrow(column.optional,
                    ExcMessage("Missing HDF5 column " + column.name + " in " +
                               filename));
    std::optional<hsize_t> row_count;
    for (std::size_t column_index = 0; column_index < present.size();
         ++column_index)
      {
        const auto &column  = present[column_index];
        const auto  dataset = open_column(file.id(), column.name);
        const auto  size    = column_size(dataset, column.name);
        AssertThrow(!row_count || *row_count == size,
                    ExcMessage("HDF5 column length mismatch for " +
                               column.name + " in " + filename));
        AssertThrow(size <= std::numeric_limits<unsigned int>::max(),
                    ExcMessage("HDF5 input column is too large: " +
                               column.name));
        row_count = size;
        const Handle<H5Tclose> type(H5Dget_type(dataset),
                                    "cannot read column type");
        if (column.type == TableColumn::Type::text)
          {
            const auto labels = read_labels(dataset, type, size);
            for (std::size_t row = 0; row < size; ++row)
              table.SetCell(column_index, row, labels[row]);
          }
        else
          {
            const auto kind = H5Tget_class(type);
            AssertThrow(kind == H5T_INTEGER || kind == H5T_FLOAT,
                        ExcMessage("HDF5 column " + column.name +
                                   " must be numeric"));
            if (size != 0)
              {
                with_dataset(file, column.name, [&](auto &numeric) {
                  const auto values =
                    numeric.template read<std::vector<double>>();
                  for (std::size_t row = 0; row < size; ++row)
                    {
                      const double value = values[row];
                      if (column.type == TableColumn::Type::integer)
                        AssertThrow(
                          std::isfinite(value) && value >= 0 &&
                            value <= std::numeric_limits<unsigned int>::max() &&
                            std::trunc(value) == value,
                          ExcMessage("Invalid boundary ID in HDF5 column " +
                                     column.name + " in " + filename));
                      table.SetCell(column_index,
                                    row,
                                    column.optional && std::isnan(value) ?
                                      std::string{} :
                                      format_number(value));
                    }
                });
              }
          }
      }
    return table;
#else
    (void)columns;
    AssertThrow(false,
                ExcMessage("HDF5 support in deal.II is required for " +
                           filename));
    return rapidcsv::Document();
#endif
  }

  struct TableOutput::Hdf5Output
  {
#ifdef DEAL_II_WITH_HDF5
    static constexpr hsize_t chunk_size = 256;

    Hdf5Output(const std::string              &filename,
               const std::vector<TableColumn> &columns,
               const bool                      append)
      : file(filename,
             append ? TableFile::Mode::append : TableFile::Mode::create)
      , columns(columns)
      , string_type(H5Tcopy(H5T_C_S1), "cannot initialize string type")
    {
      set_string_type(string_type);
      std::string names;
      for (const auto &column : columns)
        {
          if (!names.empty())
            names += '\n';
          names += column.name;
        }
      if (append)
        {
          const auto mismatch =
            ExcMessage("HDF5 table schema mismatch in " + filename);
          AssertThrow(H5Aexists(file.id(), "columns") > 0, mismatch);
          const Handle<H5Aclose> attribute(H5Aopen(file.id(),
                                                   "columns",
                                                   H5P_DEFAULT),
                                           "cannot open column names");
          const Handle<H5Tclose> type(H5Aget_type(attribute),
                                      "cannot inspect column names");
          const Handle<H5Sclose> space(H5Aget_space(attribute),
                                       "cannot inspect column names");
          AssertThrow(H5Sget_simple_extent_type(space) == H5S_SCALAR &&
                        H5Tis_variable_str(type) > 0,
                      mismatch);
          char      *existing_names = nullptr;
          const auto result         = H5Aread(attribute, type, &existing_names);
          const auto release        = [](char *value) { H5free_memory(value); };
          const std::unique_ptr<char, decltype(release)> names_buffer(
            existing_names, release);
          check(result, "cannot read column names in " + filename);
          AssertThrow(names_buffer && names == names_buffer.get(), mismatch);
          std::optional<hsize_t> existing_size;
          for (const auto &column : columns)
            {
              const auto dataset = open_column(file.id(), column.name);
              const auto size    = column_size(dataset, column.name);
              const Handle<H5Tclose> type(H5Dget_type(dataset),
                                          "cannot inspect column type");
              AssertThrow(H5Tequal(type,
                                   column_type(column.type, string_type)) > 0 &&
                            (!existing_size || *existing_size == size),
                          ExcMessage("Invalid HDF5 column " + column.name +
                                     " in " + filename));
              existing_size = size;
            }
          row_count = existing_size.value_or(0);
        }
      else
        {
          file.set_attribute<std::string>("columns", names);
          const hsize_t          initial_size = 0;
          const hsize_t          max_size     = H5S_UNLIMITED;
          const Handle<H5Sclose> space(H5Screate_simple(1,
                                                        &initial_size,
                                                        &max_size),
                                       "cannot create dataspace");
          const Handle<H5Pclose> properties(H5Pcreate(H5P_DATASET_CREATE),
                                            "cannot create dataset properties");
          check(H5Pset_chunk(properties, 1, &chunk_size),
                "cannot set chunk size");
          for (const auto &column : columns)
            {
              const Handle<H5Dclose> dataset(
                H5Dcreate2(file.id(),
                           column.name.c_str(),
                           column_type(column.type, string_type),
                           space,
                           H5P_DEFAULT,
                           properties,
                           H5P_DEFAULT),
                "cannot create column " + column.name);
            }
        }
    }

    void
    flush()
    {
      if (rows.empty())
        return;
      const hsize_t count    = rows.size();
      const hsize_t size     = row_count + count;
      std::size_t   extended = 0;
      try
        {
          for (std::size_t index = 0; index < columns.size(); ++index)
            {
              const auto &column  = columns[index];
              const auto  dataset = open_column(file.id(), column.name);
              check(H5Dset_extent(dataset, &size),
                    "cannot extend " + column.name);
              ++extended;
              if (column.type == TableColumn::Type::real)
                {
                  std::vector<double> values;
                  values.reserve(count);
                  for (const auto &row : rows)
                    {
                      // TableOutput writes locale-independent CSV fields.
                      const auto &field = row[index];
                      if (field == "nan" || field == "-nan")
                        values.push_back(
                          std::numeric_limits<double>::quiet_NaN());
                      else if (field == "inf" || field == "-inf")
                        values.push_back(
                          (field.front() == '-' ? -1. : 1.) *
                          std::numeric_limits<double>::infinity());
                      else
                        {
                          std::istringstream input(field);
                          input.imbue(std::locale::classic());
                          double value;
                          AssertThrow((input >> value) && input.eof(),
                                      ExcMessage(
                                        "Invalid value for HDF5 column " +
                                        column.name));
                          values.push_back(value);
                        }
                    }
                  with_dataset(file, column.name, [&](auto &numeric) {
                    numeric.write_hyperslab(values, {row_count}, {count});
                  });
                }
              else
                {
                  const Handle<H5Sclose> space(H5Dget_space(dataset),
                                               "cannot open column dataspace");
                  check(H5Sselect_hyperslab(space,
                                            H5S_SELECT_SET,
                                            &row_count,
                                            nullptr,
                                            &count,
                                            nullptr),
                        "cannot select write range");
                  const Handle<H5Sclose> memory(
                    H5Screate_simple(1, &count, nullptr),
                    "cannot create memory dataspace");
                  if (column.type == TableColumn::Type::integer)
                    {
                      std::vector<long long> values;
                      values.reserve(count);
                      for (const auto &row : rows)
                        values.push_back(std::stoll(row[index]));
                      check(H5Dwrite(dataset,
                                     H5T_NATIVE_LLONG,
                                     memory,
                                     space,
                                     H5P_DEFAULT,
                                     values.data()),
                            "cannot write " + column.name);
                    }
                  else
                    {
                      std::vector<const char *> values;
                      values.reserve(count);
                      for (const auto &row : rows)
                        {
                          AssertThrow(
                            row[index].find('\0') == std::string::npos,
                            ExcMessage("Embedded NUL in HDF5 column " +
                                       column.name));
                          values.push_back(row[index].c_str());
                        }
                      check(H5Dwrite(dataset,
                                     string_type,
                                     memory,
                                     space,
                                     H5P_DEFAULT,
                                     values.data()),
                            "cannot write " + column.name);
                    }
                }
            }
          check(H5Fflush(file.id(), H5F_SCOPE_LOCAL), "cannot flush table");
        }
      catch (...)
        {
          for (std::size_t index = 0; index < extended; ++index)
            {
              const auto dataset = open_column(file.id(), columns[index].name);
              H5Dset_extent(dataset, &row_count);
            }
          throw;
        }
      row_count = size;
      rows.clear();
    }

    TableFile                             file;
    std::vector<TableColumn>              columns;
    Handle<H5Tclose>                      string_type;
    hsize_t                               row_count = 0;
    std::vector<std::vector<std::string>> rows;
    std::exception_ptr                    write_error;
#endif
  };

  TableOutput::TableOutput() = default;
  TableOutput::~TableOutput()
  {
    if (hdf5 && std::uncaught_exceptions() == 0)
      try
        {
          close();
        }
      catch (...)
        {
          // Explicit close reports failures, including in MPI.
        }
  }

  void
  TableOutput::open(const std::string              &filename,
                    const std::vector<TableColumn> &columns,
                    const bool                      append)
  {
    close();
    if (is_hdf5_path(filename))
      {
#ifdef DEAL_II_WITH_HDF5
        hdf5 = std::make_unique<Hdf5Output>(
          filename,
          columns,
          append && std::filesystem::exists(filename) &&
            std::filesystem::file_size(filename) != 0);
#else
        AssertThrow(false,
                    ExcMessage("HDF5 support in deal.II is required for " +
                               filename));
#endif
        return;
      }
    const bool header = !append || !std::filesystem::exists(filename) ||
                        std::filesystem::file_size(filename) == 0;
    csv.open(filename, append ? std::ios::app : std::ios::trunc);
    AssertThrow(csv, ExcMessage("Cannot open " + filename));
    if (header)
      {
        std::vector<std::string> names;
        names.reserve(columns.size());
        for (const auto &column : columns)
          names.push_back(column.name);
        write(names);
      }
  }

  bool
  TableOutput::is_open() const
  {
    return hdf5 || csv.is_open();
  }

  bool
  TableOutput::is_hdf5() const
  {
    return hdf5 != nullptr;
  }

  void
  TableOutput::write(const std::vector<std::string> &row)
  {
#ifdef DEAL_II_WITH_HDF5
    if (hdf5)
      {
        AssertThrow(row.size() == hdf5->columns.size(), ExcInternalError());
        if (hdf5->write_error)
          return;
        try
          {
            hdf5->rows.push_back(row);
            if (hdf5->rows.size() == Hdf5Output::chunk_size)
              hdf5->flush();
          }
        catch (...)
          {
            // Accepted-step diagnostics are written from a rank-local path
            // inside an IDA callback. Report failures at the next flush.
            hdf5->write_error = std::current_exception();
          }
        return;
      }
#endif
    write_csv_record(csv, row);
    flush();
  }

  void
  TableOutput::flush()
  {
#ifdef DEAL_II_WITH_HDF5
    if (hdf5)
      {
        if (hdf5->write_error)
          std::rethrow_exception(hdf5->write_error);
        hdf5->flush();
        return;
      }
#endif
    csv.flush();
    AssertThrow(csv.good(), ExcMessage("Cannot flush CSV output."));
  }

  void
  TableOutput::close()
  {
    if (!is_open())
      return;
    flush();
#ifdef DEAL_II_WITH_HDF5
    if (hdf5)
      {
        hdf5->file.close();
        hdf5.reset();
        return;
      }
#endif
    csv.close();
    AssertThrow(csv.good(), ExcMessage("Cannot close CSV output."));
  }

  std::ofstream &
  TableOutput::csv_stream()
  {
    return csv;
  }
} // namespace MetricFlowX::internal
