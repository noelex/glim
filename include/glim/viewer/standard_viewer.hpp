#pragma once

#include <mutex>
#include <atomic>
#include <thread>
#include <memory>
#include <vector>
#include <unordered_map>
#include <optional>
#include <boost/weak_ptr.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <gtsam_points/util/gtsam_migration.hpp>
#include <glim/viewer/live_mapping_viewer.hpp>
#include <gtsam_points/util/runnning_statistics.hpp>

namespace spdlog {
class logger;
}

namespace gtsam {
class NonlinearFactor;
}

namespace glim {

class TrajectoryManager;
class MappingCapacity;
class MappingStatus;
struct EstimationFrame;

struct SubMapMemoryStats;
struct FactorMemoryStats;

class StandardViewer : public LiveMappingViewer {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  StandardViewer();
  virtual ~StandardViewer();

  virtual bool ok() const override;
  void set_mapping_state(State state, const std::string& reason, const std::string& save_error) override;

  void set_playback(const Playback& playback) override;
  void invoke(const std::function<void()>& task);

private:
  Eigen::Isometry3f resolve_pose(const std::shared_ptr<const EstimationFrame>& frame);

  void set_callbacks();
  void viewer_loop();

  bool drawable_filter(const std::string& name);
  void drawable_selection();
  void mapping_status_ui();
  void sample_memory();
  void mapping_capacity_ui();
  void update_stop_marker();

private:
  std::atomic_bool viewer_started;
  std::atomic_bool request_to_terminate;
  std::atomic_bool kill_switch;
  std::thread thread;

  // Accessed only on the viewer thread.
  std::optional<State> mapping_state;
  friend class MappingStatus;
  std::unique_ptr<MappingStatus> status;
  std::unique_ptr<MappingCapacity> capacity;
  double next_memory_sample = 0.0;
  std::string gpu_memory_usage;
  std::string stop_reason;
  std::string save_error;
  bool show_stop_dialog = false;
  bool exit_after_save = false;
  std::optional<Eigen::Isometry3f> map_endpoint;

  bool enable_backface_culling;
  Eigen::Vector2f backface_culling_range;

  bool enable_partial_rendering;
  int partial_rendering_budget;

  bool track;
  bool show_current_coord;
  bool show_current_points;
  int camera_mode;
  int odom_color_mode;
  int submap_color_mode;

  bool show_odometry_scans;
  bool show_odometry_keyframes;
  bool show_odometry_factors;

  bool show_submaps;
  bool show_factors;

  bool show_odometry_status;
  int last_id;
  int last_num_points;
  std::pair<double, double> last_point_stamps;
  Eigen::Vector3d last_imu_vel;
  Eigen::Matrix<double, 6, 1> last_imu_bias;
  double last_median_distance;
  std::vector<double> last_voxel_resolutions;

  using FactorLine = std::tuple<Eigen::Vector3f, Eigen::Vector3f, Eigen::Vector4f, Eigen::Vector4f>;
  using FactorLineGetter = std::function<std::optional<FactorLine>(const gtsam::NonlinearFactor*)>;
  std::vector<std::pair<gtsam_points::weak_ptr<gtsam::NonlinearFactor>, FactorLineGetter>> odometry_factor_lines;
  std::unordered_map<std::uint64_t, Eigen::Isometry3f> odometry_poses;

  bool show_mapping_tools;
  float min_overlap;

  bool show_memory_stats;
  int submap_memstats_count;
  std::vector<SubMapMemoryStats> submap_memstats;

  int global_factor_stats_count;
  std::vector<FactorMemoryStats> global_factor_memstats;

  size_t total_gl_bytes;

  double point_size;
  bool point_size_metric;
  bool point_shape_circle;

  int z_range_mode;
  Eigen::Vector2f z_range;
  Eigen::Vector2f auto_z_range;
  double last_submap_z;
  double points_alpha;
  double factors_alpha;

  bool auto_intensity_range;
  Eigen::Vector2f intensity_range;
  gtsam_points::RunningStatistics<double> intensity_dist;

  std::unique_ptr<TrajectoryManager> trajectory;
  std::vector<Eigen::Isometry3f> submap_keyframes;

  std::vector<std::pair<int, int>> global_between_factors;

  // Used only by the global mapping worker while preparing viewer snapshots.
  bool map_gravity_anchored = false;

  std::mutex invoke_queue_mutex;
  std::vector<std::function<void()>> invoke_queue;

  // Logging
  std::shared_ptr<spdlog::logger> logger;
};
}  // namespace glim
