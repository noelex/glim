#include "mapping_capacity.hpp"

#include <algorithm>
#include <cmath>

namespace glim {

MappingCapacity::MappingCapacity(Params params) : params(params), recent_spacing(params.meters_per_keyframe) {}

void MappingCapacity::add_odometry(double stamp, const Eigen::Vector2d& position) {
  if (!position.allFinite() || !std::isfinite(stamp) || stamp <= last_stamp) return;

  // Sample over half a second so small stationary pose fluctuations do not
  // accumulate as distance traveled. Never bridge an interruption in odometry.
  const double dt = stamp - last_stamp;
  if (last_stamp >= 0 && dt < 0.5) return;
  const double step = (position - last_position).norm();
  const bool moving = last_stamp >= 0 && dt <= 1.5 && step >= 0.05;
  last_stamp = stamp;
  last_position = position;
  if (moving) {
    traveled += step;
    moving_seconds += dt;
    // Start with the mean speed, then favor the last 20 moving seconds.
    speed += dt / std::min(20.0, moving_seconds) * (step / dt - speed);
    if (moving_seconds >= 3.0 && traveled >= 2.0) {
      if (auto remaining = remaining_distance()) time_estimate = *remaining / speed;
    }
  }

  trajectory.push_back({stamp, traveled});
  while (trajectory.front().stamp < stamp - 120.0) trajectory.pop_front();
}

void MappingCapacity::add_keyframe(double stamp) {
  if (!enabled()) return;
  ++keyframes;
  while (trajectory.size() > 1 && trajectory[1].stamp <= stamp) trajectory.pop_front();
  if (trajectory.empty() || trajectory.front().stamp > stamp) {
    // Keep counting pending keyframes, but never measure across missing history.
    block_start.reset();
    return;
  }
  last_keyframe_distance = trajectory.front().meters;
  if (keyframes % params.keyframes_per_submap != 0) return;

  // The first available block boundary after a gap only restores the baseline.
  const double meters = last_keyframe_distance - block_start.value_or(last_keyframe_distance);
  block_start = last_keyframe_distance;
  if (meters <= 0.0) return;  // Stationary scans consume capacity but do not predict travel distance.
  measured_meters += meters;
  ++measured_blocks;
  recent_spacing += (meters / params.keyframes_per_submap - recent_spacing) / std::min(10.0, measured_blocks + 1.0);
}

void MappingCapacity::add_submap(size_t bytes) {
  ++submaps;
  measured_bytes += bytes;
  recent_bytes += (bytes - recent_bytes) / std::min(10.0, static_cast<double>(submaps));
}

void MappingCapacity::update_memory(size_t free_bytes, size_t total_bytes) {
  if (!enabled() || total_bytes == 0 || free_bytes > total_bytes || (!submaps && params.bytes_per_submap <= 0)) {
    estimated_total.reset();
    return;
  }
  // Leave room for the front end, optimizer workspaces and other GPU users.
  constexpr double max_reserve_bytes = 512.0 * 1024 * 1024;
  const double reserve = std::min(0.05 * total_bytes, max_reserve_bytes);
  const double budget = std::max(0.0, free_bytes - reserve);

  // Seed with one virtual submap. Use the more conservative of the whole
  // session and recent observations when the environment changes.
  const double seed = params.bytes_per_submap > 0 ? 1.0 : 0.0;
  const double bytes = std::max(recent_bytes, (measured_bytes + params.bytes_per_submap) / (submaps + seed));
  const double mean_spacing = (params.meters_per_keyframe + measured_meters / params.keyframes_per_submap) / (measured_blocks + 1);
  const double spacing = std::min(mean_spacing, recent_spacing);
  if (!(bytes > 0 && spacing > 0 && std::isfinite(spacing))) {
    estimated_total.reset();
    return;
  }

  // Free memory already excludes inserted submaps. Also charge keyframes in
  // flight and the path since the last keyframe processed by the back end.
  const double pending = std::max(0.0, static_cast<double>(keyframes) - submaps * params.keyframes_per_submap);
  const double slots = std::floor(budget / bytes) * params.keyframes_per_submap - pending;
  const double total = std::max(traveled, last_keyframe_distance + slots * spacing);
  // Memory is sampled once per second. Report losses immediately, but ease
  // into a longer range when the first measured submaps replace the seed.
  if (estimated_total && total > *estimated_total) {
    *estimated_total += 0.1 * (total - *estimated_total);
  } else {
    estimated_total = total;
  }
}

std::optional<double> MappingCapacity::remaining_distance() const {
  if (!estimated_total) return std::nullopt;
  return std::max(0.0, *estimated_total - traveled);
}

std::optional<double> MappingCapacity::remaining_seconds() const {
  if (!time_estimate) return std::nullopt;
  const auto remaining = remaining_distance();
  if (!remaining) return std::nullopt;
  return *remaining > 0 ? *time_estimate : 0.0;
}

}  // namespace glim
