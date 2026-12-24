#pragma once

#include <atomic>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <glim/mapping/global_mapping.hpp>
#include <glim/util/concurrent_vector.hpp>

namespace spdlog {
class logger;
}

namespace glim {

struct OverlapStatus {
  enum class State { IDLE, RUNNING, FINISHED, FAILED };
  State state = State::IDLE;
  std::string message;
  int step = 0;
  int total = 0;
  bool busy() const { return state == State::RUNNING; }
};

/**
 * @brief Global mapping executor to wrap and asynchronously run a global mapping object
 * @note  All the exposed public methods except for save() are thread-safe
 *
 */
class AsyncGlobalMapping {
public:
  /**
   * @brief Construct a new Async Global Mapping object
   * @param global_mapping         Global mapping object
   * @param optimization_interval  Optimizer is updated every this interval even if no additional values and factors are given
   */
  AsyncGlobalMapping(const std::shared_ptr<glim::GlobalMappingBase>& global_mapping, const int optimization_interval_sec = 5);

  /**
   * @brief Destroy the Async Global Mapping object
   */
  ~AsyncGlobalMapping();

#ifdef GLIM_USE_OPENCV
  /**
   * @brief Insert an image
   * @param stamp   Timestamp
   * @param image   Image
   */
  void insert_image(const double stamp, const cv::Mat& image);
#endif

  /**
   * @brief Insert an IMU frame
   * @param stamp         Timestamp
   * @param linear_acc    Linear acceleration
   * @param angular_vel   Angular velocity
   */
  void insert_imu(const double stamp, const Eigen::Vector3d& linear_acc, const Eigen::Vector3d& angular_vel);

  /**
   * @brief Insert a SubMap
   * @param submap  SubMap
   */
  void insert_submap(const SubMap::Ptr& submap);

  /**
   * @brief Wait for the global mapping thread
   */
  void join();

  // After join(), the replay thread can still service manual edits without
  // restarting periodic optimization.
  bool has_pending_requests() const { return !graph_requests.empty(); }
  void process_pending_requests();
  void prepare_for_inspection();
  bool save_snapshot(const std::string& path);

  /**
   * @brief Number of data in the input queue (for load control)
   * @return Input queue size
   */
  int workload() const;

  /**
   * @brief Save the mapping result
   * @note  This method may not be thread-safe and is expected to be called after join()
   * @param path    Save path
   */
  bool save(const std::string& path);

  gtsam_points::PointCloud::Ptr export_points();

  /// The viewer can stop an offline loop without waiting for the current solve.
  void set_continuous_optimization(bool enabled);
  GlobalMapping::OptimizationPhase optimization_phase() const {
    const auto state = optimization.load();
    return state.running() ? state.phase : GlobalMapping::OptimizationPhase::STOPPED;
  }
  bool optimization_limit_reached() const { return optimization.load().phase == GlobalMapping::OptimizationPhase::LIMIT_REACHED; }

  /// Includes queued work and merge trials. Reading progress never locks the graph.
  OverlapStatus overlap_status() const;

  /// Queue a read-only preview alongside other graph edits.
  std::future<GraphConnectivity> preview_pruning(const std::vector<SubmapRange>& ranges);
  std::future<std::shared_ptr<const LoopSnapshot>> loop_snapshot();
  void prune_submaps(const std::vector<SubmapRange>& ranges);

  /// Load the additional session under the same lock as ongoing optimization.
  bool load_additional_map(const std::string& path);
  std::size_t change_registration_levels(
    GlobalMapping::RegistrationAction action,
    const GlobalMapping::RefinementProgress& progress,
    bool* limit_reached = nullptr);

  std::shared_ptr<glim::GlobalMappingBase> get_global_mapping() {
    std::lock_guard<std::mutex> lock(global_mapping_mutex);
    return global_mapping;
  }

private:
  void run();
  void apply_graph_requests();
  void find_overlaps(GlobalMappingBase& map, double min_overlap);

private:
  std::atomic_bool kill_switch;      ///< Flag to stop the thread immediately (Hard kill switch)
  std::atomic_bool end_of_sequence;  ///< Flag to stop the thread when the input queues become empty (Soft kill switch)
  std::thread thread;

#ifdef GLIM_USE_OPENCV
  ConcurrentVector<std::pair<double, cv::Mat>> input_image_queue;
#endif
  ConcurrentVector<Eigen::Matrix<double, 7, 1>> input_imu_queue;
  ConcurrentVector<SubMap::Ptr> input_submap_queue;

  int optimization_interval;
  std::atomic<GlobalMapping::OptimizationState> optimization{GlobalMapping::OptimizationState{}};
  std::atomic_bool optimize_pending{false};
  mutable std::mutex overlap_mutex;
  OverlapStatus overlap;
  ConcurrentVector<std::function<void(GlobalMappingBase&)>> graph_requests;

  std::mutex global_mapping_mutex;
  std::shared_ptr<glim::GlobalMappingBase> global_mapping;

  int optimize_callback_id;
  int graph_factors_callback_id;
  int merge_sessions_callback_id;
  int recover_callback_id;
  int find_overlaps_callback_id;

  // Logging
  std::shared_ptr<spdlog::logger> logger;
};

}  // namespace  glim
