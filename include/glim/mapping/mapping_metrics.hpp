#pragma once

#include <chrono>
#include <optional>
#include <Eigen/Core>
#include <glim/util/callback_slot.hpp>

namespace glim {

// Value snapshots only. No frame, GPU buffer or optimizer crosses into the UI.
struct MappingMetrics {
  using Clock = std::chrono::steady_clock;
  static double ms(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
  }

  struct Local {
    int id = -1;
    Clock::time_point created;
    double local_ms = 0, solve_ms = 0, merge_ms = 0;
    std::optional<double> covariance_ms, imu_coverage;
    bool gravity_enabled = false;
    int missing_gravity = 0;
    // Both samples refer to the origin IMU scan in odometry coordinates.
    std::optional<Eigen::Vector3d> estimated_down, applied_down;
  };

  static CallbackSlot<void(double)> on_odometry;
  static CallbackSlot<void(bool)> on_feedback;
  static CallbackSlot<void(const Local&)> on_local;
  static CallbackSlot<void(int, Clock::time_point)> on_submit;
  static CallbackSlot<void(int, Clock::time_point, Clock::time_point)> on_global;
};
}  // namespace glim
