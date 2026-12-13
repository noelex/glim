#pragma once

#include <mutex>
#include <stdexcept>
#include <string>
#include <glim/odometry/estimation_frame.hpp>

namespace glim {

// Optional failure channel from the odometry worker to its owner.
class OdometryHealth {
public:
  std::string error() const {
    std::lock_guard<std::mutex> lock(mutex);
    return failure;
  }

  static void validate(const EstimationFrame& frame) {
    const char* invalid = nullptr;
    if (!frame.T_world_imu.matrix().allFinite() || !frame.T_world_lidar.matrix().allFinite()) invalid = "pose";
    else if (!frame.v_world_imu.allFinite()) invalid = "velocity";
    else if (!frame.imu_bias.allFinite()) invalid = "IMU bias";
    if (invalid) throw std::runtime_error(std::string("Non-finite odometry ") + invalid + " at " + std::to_string(frame.stamp));
  }

  // Only mark a confirmed absence of registration support. Initialization and
  // estimators without inlier statistics must not be counted as failed scans.
  inline static const std::string no_lidar_support = "no_lidar_support";

private:
  friend class AsyncOdometryEstimation;

  void fail(const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex);
    if (failure.empty()) failure = reason;
  }

  mutable std::mutex mutex;
  std::string failure;
};

}  // namespace glim
