#include <glim/util/serialization.hpp>
#include <glim/util/checked_output.hpp>

#include <spdlog/spdlog.h>
#include <gtsam/base/serialization.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>

namespace glim {
namespace {
template <typename T>
void write_archive(const T& data, const std::string& path) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("failed to open " + path);
  try {
    gtsam::serializeToBinaryStream(data, stream);
  } catch (const boost::archive::archive_exception& e) {
    // Retrying with fewer factors cannot fix a disk error.
    if (!stream || e.code == boost::archive::archive_exception::output_stream_error) {
      throw std::runtime_error("failed to write " + path);
    }
    throw;
  } catch (const std::exception& e) {
    throw std::runtime_error("failed to serialize " + path + ": " + e.what());
  }
  close_checked(stream, path);
}
}  // namespace

void serializeToBinaryFile(const gtsam::NonlinearFactorGraph& graph, const std::string& path, bool only_serializable) {
  try {
    write_archive(graph, path);
    return;
  } catch (boost::archive::archive_exception e) {
    spdlog::warn("failed to serialize factor graph!!");
    spdlog::warn(e.what());

    if (!only_serializable) {
      throw e;
    }
  }

  spdlog::warn("retrying to serialize factor graph with only serializable factor types");

  gtsam::NonlinearFactorGraph ser;
  for (const auto& factor : graph) {
    try {
      gtsam::serializeBinary(factor);
      ser.add(factor);
    } catch (boost::archive::archive_exception e) {
      factor->print();
    }
  }

  write_archive(ser, path);
}

void serializeToBinaryFile(const gtsam::Values& values, const std::string& path, bool only_serializable) {
  try {
    write_archive(values, path);
    return;
  } catch (boost::archive::archive_exception e) {
    spdlog::warn("failed to serialize values!!");
    spdlog::warn(e.what());

    if (!only_serializable) {
      throw e;
    }
  }

  spdlog::warn("retrying to serialize values with only serializable value types");

  gtsam::Values ser;
  for (const auto& value : values) {
    try {
      gtsam::serializeBinary(value.value);
      ser.insert(value.key, value.value);
    } catch (boost::archive::archive_exception e) {
      std::cout << "key=" << value.key << std::endl;
      value.value.print();
    }
  }

  write_archive(ser, path);
}

}  // namespace glim
