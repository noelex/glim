#pragma once

#include "gravity_overlay.hpp"
#include <glim/mapping/mapping_metrics.hpp>
#include <glim/odometry/scan_geometry.hpp>
#include <glim/viewer/live_mapping_viewer.hpp>

#include <deque>
#include <map>

namespace gtsam {
class NonlinearFactorGraph;
}

namespace glim {
class StandardViewer;

struct TimingHistory {
  std::vector<float> samples;
  void add(double value) {
    if (samples.size() == 30) samples.erase(samples.begin());
    samples.push_back(value);
  }
};

struct SubmapStats {
  std::optional<MappingMetrics::Local> local;
  std::optional<double> wait_ms, global_ms;
  std::optional<gravity::Observation> observation;
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
};

// Updated in FIFO order on the viewer thread. The local and global workers
// can be several submaps apart, so never pair samples by arrival time.
struct MappingHistory {
  static constexpr size_t gravity_window = 30;
  using Clock = MappingMetrics::Clock;
  using MapDirections = std::map<int, Eigen::Vector3d>;
  TimingHistory odometry, local, global;
  std::map<int, SubmapStats> stats;
  std::deque<std::pair<int, Clock::time_point>> pending;
  std::deque<MappingMetrics::Local> recent;
  std::deque<MappingMetrics::Local> mapped;
  MapDirections map_directions;
  bool global_enabled = true;
  size_t completed = 0;
  std::optional<int> last_completed;

  void generated(const MappingMetrics::Local& sample) {
    stats[sample.id].local = sample;
    local.add(sample.local_ms);
    if (recent.size() == gravity_window) recent.pop_front();
    recent.push_back(sample);
    if (global_enabled) pending.emplace_back(sample.id, sample.created);
  }

  // Move the entire inclinometer to the new graph snapshot together. Local
  // timing and missing-gravity warnings still follow the newest local sample.
  void update_map(const std::vector<int>& ids, MapDirections directions) {
    map_directions = std::move(directions);
    mapped.clear();
    if (map_directions.empty()) return;
    for (size_t i = ids.size() - std::min(ids.size(), gravity_window); i < ids.size(); ++i) {
      const auto it = stats.find(ids[i]);
      if (it != stats.end() && it->second.local) mapped.push_back(*it->second.local);
    }
  }

  const auto& gravity_samples() const { return mapped.empty() ? recent : mapped; }

  std::optional<Eigen::Vector3d> map_down(int id) const {
    const auto it = map_directions.find(id);
    if (it == map_directions.end()) return std::nullopt;
    return it->second;
  }

  void submitted(int id, Clock::time_point stamp) {
    // Custom submapping backends may not supply local timings.
    if (!stats[id].local) pending.emplace_back(id, stamp);
  }

  void processed(int id, Clock::time_point start, Clock::time_point end) {
    auto& item = stats[id];
    if (!pending.empty() && pending.front().first == id) {
      item.wait_ms = MappingMetrics::ms(pending.front().second, start);
      pending.pop_front();
    }
    item.global_ms = MappingMetrics::ms(start, end);
    global.add(*item.global_ms);
    last_completed = id;
    ++completed;
  }

  double age(Clock::time_point now) const {
    return pending.empty() ? 0.0 : std::chrono::duration<double>(now - pending.front().second).count();
  }
};

// The marker is anchored in odometry. Apply the latest map correction at draw time.
struct DegeneracyOverlay {
  GeometryState state;
  Eigen::Isometry3d odom_from_marker;

  static std::optional<DegeneracyOverlay> make(
    GeometryState state,
    const Eigen::Vector3d& lidar,
    const Eigen::Vector3d& down,
    const std::optional<HorizontalConstraints>& constraints);
  void draw(const inspector::Projection& projection, const Eigen::Isometry3d& map_from_odom) const;
};

class MappingStatus {
public:
  using State = LiveMappingViewer::State;
  explicit MappingStatus(StandardViewer& viewer);
  ~MappingStatus();

  void draw(State state, bool show_submaps);
  static const char* title(State state);
  static bool has_gravity_reference(const gtsam::NonlinearFactorGraph& graph);
  LiveMappingViewer::Playback playback;
  MappingHistory history;
  bool replay = false;

private:
  void timings();
  void inclinometer();
  void arrows();
  StandardViewer& viewer;
  std::optional<GeometryMonitor> geometry;
  std::optional<HorizontalConstraints> constraints;
  std::optional<DegeneracyOverlay> degeneracy;
  int geometry_callback;
  bool show_degeneracy = true;
  bool show_gravity = false;
  bool gravity_enabled = false;
  bool feedback_enabled = false;
  bool feedback_active = false;
  int odom_callback, feedback_callback, local_callback, submit_callback, global_callback;
};
}  // namespace glim
