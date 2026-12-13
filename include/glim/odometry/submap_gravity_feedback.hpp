#pragma once

#include <limits>
#include <mutex>
#include <optional>
#include <Eigen/Core>

namespace glim {

struct SubMap;

/// Shared only by the odometry stream and the local mapper consuming its frames.
class SubmapGravityFeedback {
public:
  static constexpr const char* key = "glim.submap_gravity_feedback";
  // Per-scan gravity vector in the odometry frame (m/s²), independent of later updates.
  static constexpr const char* deskew_gravity_key = "glim.deskew_gravity";

  /// Called by local mapping when a submap of marginalized frames is complete.
  void observe(const SubMap& submap);

  /// Called by odometry before integrating a new scan interval. Empty means keep the current gravity.
  std::optional<Eigen::Vector3d> advance(double stamp, double dt);

private:
  std::mutex mutex;
  double last_stamp = -std::numeric_limits<double>::infinity();
  std::optional<Eigen::Vector3d> previous;
  std::optional<Eigen::Vector3d> target;
  Eigen::Vector3d down = -Eigen::Vector3d::UnitZ();
};

}  // namespace glim
