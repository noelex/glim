#include <glim/odometry/submap_gravity_feedback.hpp>

#include <algorithm>
#include <cmath>

#include <glim/mapping/sub_map.hpp>

namespace glim {
namespace {
constexpr double degree = 0.017453292519943295;
constexpr double max_target_age = 30.0;  // Includes the smoother lag and the local mapping delay.
constexpr double max_disagreement = 6.0 * degree;  // Three times the submap uncertainty floor.
constexpr double time_constant = 5.0;
constexpr double max_rate = 0.5 * degree;
}  // namespace

void SubmapGravityFeedback::observe(const SubMap& submap) {
  if (submap.odom_frames.empty() || submap.frames.size() != submap.odom_frames.size()) {
    return;
  }

  const double stamp = submap.odom_frames.back()->stamp;
  std::lock_guard<std::mutex> lock(mutex);
  if (!std::isfinite(stamp) || stamp <= last_stamp) {
    return;
  }

  target.reset();
  last_stamp = stamp;
  const auto& center = submap.origin_odom_frame();
  if (!submap.gravity || center->frame_id != FrameID::IMU) {
    previous.reset();
    return;
  }

  // The optimized origin is in the locally leveled frame. Use the original
  // odometry pose of that same IMU sample to recover down in the odometry frame.
  const Eigen::Vector3d sample = center->T_world_imu.linear() * submap.gravity->direction;
  if (!sample.allFinite() || std::abs(sample.norm() - 1.0) > 1e-4) {
    previous.reset();
    return;
  }
  // Long submaps can outlast the previous target. Check age only when applying the new target.
  if (previous && sample.dot(*previous) >= std::cos(max_disagreement)) {
    target = (sample + *previous).normalized();
  }
  previous = sample;
}

std::optional<Eigen::Vector3d> SubmapGravityFeedback::advance(double stamp, double dt) {
  std::lock_guard<std::mutex> lock(mutex);
  if (!target || !std::isfinite(stamp) || stamp < last_stamp || stamp - last_stamp > max_target_age || !(dt > 0.0)) {
    return std::nullopt;
  }

  const Eigen::Vector3d axis = down.cross(*target);
  const double angle = std::atan2(axis.norm(), down.dot(*target));
  if (angle < 1e-6 || axis.squaredNorm() < 1e-16) {
    return std::nullopt;
  }

  // Don't make a large correction on the first scan after a gap.
  dt = std::min(dt, 0.25);
  const double step = std::min(max_rate * dt, angle * (1.0 - std::exp(-dt / time_constant)));
  down = Eigen::AngleAxisd(step, axis.normalized()) * down;
  return down;
}

}  // namespace glim
