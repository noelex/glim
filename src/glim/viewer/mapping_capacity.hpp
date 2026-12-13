#pragma once

#include <cstddef>
#include <deque>
#include <optional>
#include <Eigen/Core>

namespace glim {

struct SubMap;

// All samples are consumed on the viewer thread. Distances use odometry before
// global corrections, so a loop closure cannot change the distance travelled.
class MappingCapacity {
public:
  struct Params {
    int keyframes_per_submap;
    double meters_per_keyframe;
    double bytes_per_submap;
    double extra_source_fraction = 0;
  };

  explicit MappingCapacity(Params params);
  static Params from_config();

  void add_odometry(double stamp, const Eigen::Vector2d& position);
  void add_keyframe(double stamp);
  void add_submap(const SubMap& submap, size_t render_bytes);
  void add_submap(size_t bytes);
  void update_memory(size_t free_bytes, size_t total_bytes);

  bool enabled() const { return params.keyframes_per_submap > 0; }
  double distance() const { return traveled; }
  std::optional<double> remaining_distance() const;
  std::optional<double> remaining_seconds() const;

private:
  Params params;
  double last_stamp = -1;
  Eigen::Vector2d last_position = Eigen::Vector2d::Zero();
  double traveled = 0;
  double moving_seconds = 0;
  double speed = 0;
  std::optional<double> time_estimate;

  // Submapping consumes marginalized frames several seconds behind odometry.
  struct Sample {
    double stamp;
    double meters;
  };
  std::deque<Sample> trajectory;
  size_t keyframes = 0;
  double last_keyframe_distance = 0;
  std::optional<double> block_start = 0.0;
  double measured_meters = 0;
  size_t measured_blocks = 0;
  double recent_spacing = 0;

  size_t submaps = 0;
  double measured_bytes = 0;
  double recent_bytes = 0;
  std::optional<double> estimated_total;
};

}  // namespace glim
