#pragma once

#include <any>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <glim/mapping/graph_edit.hpp>
#include <glim/mapping/global_mapping_base.hpp>
#include <glim/mapping/map_export.hpp>

namespace gtsam {
class Values;
class NonlinearFactorGraph;
}  // namespace gtsam

namespace gtsam_points {
class ISAM2Ext;
class StreamTempBufferRoundRobin;
struct ISAM2ResultExt;
}  // namespace gtsam_points

namespace glim {

class IMUIntegration;
struct LoopSnapshot;

/**
 * @brief Global mapping parameters
 */
struct GlobalMappingParams : RegistrationParams {
public:
  GlobalMappingParams();
  ~GlobalMappingParams();

public:
  bool enable_gpu;
  bool enable_imu;
  bool enable_optimization;
  bool offline = false;  ///< Use precise incremental updates with explicit full passes in the offline viewer.
  bool enable_gravity_factor;
  double gravity_factor_sigma;  ///< Fixed angular standard deviation in radians.
  bool enable_between_factors;
  std::string between_registration_type;

  std::string registration_error_factor_type;
  double max_implicit_loop_distance;
  double min_implicit_loop_overlap;

  bool use_isam2_dogleg;
  double isam2_relinearize_skip;
  double isam2_relinearize_thresh;

  double init_pose_damping_scale;
};

/**
 * @brief Global mapping
 */
class GlobalMapping : public GlobalMappingBase {
public:
  GlobalMapping(const GlobalMappingParams& params = GlobalMappingParams());
  virtual ~GlobalMapping();

  virtual void insert_imu(const double stamp, const Eigen::Vector3d& linear_acc, const Eigen::Vector3d& angular_vel) override;
  virtual void insert_submap(const SubMap::Ptr& submap) override;

  virtual void find_overlapping_submaps(double min_overlap) override;
  virtual void add_graph_factors(const gtsam::NonlinearFactorGraph& factors) override;
  virtual void optimize() override;
  void optimize_incremental() override;
  enum class OptimizationPhase { STOPPED, INCREMENTAL, VERIFY, LIMIT_REACHED };
  struct OptimizationState {
    OptimizationPhase phase = OptimizationPhase::STOPPED;
    int steps_in_phase = 0;
    bool running() const { return phase == OptimizationPhase::INCREMENTAL || phase == OptimizationPhase::VERIFY; }
  };
  /// Run one offline iteration and return the state to schedule next.
  OptimizationState optimize_continuous_step(OptimizationState state);
  bool can_refine() const { return params.offline && params.enable_optimization; }

  enum class RegistrationAction { REFINE, RESTORE_COARSE };
  using RefinementProgress = std::function<void(int step, int total, const std::string& message)>;
  /// Report the trial outcome only when Find commits the removal of all temporary merges.
  std::optional<OptimizationPhase> find_overlapping_submaps(double min_overlap, const RefinementProgress& progress, std::size_t* found = nullptr);
  /// Run the edit on a trial graph. Returns the number of changed VGICP factors.
  /// A valid edit is kept even if full checks exhaust their budget. In that
  /// case limit_reached reports that further optimization may be useful.
  std::size_t change_registration_levels(RegistrationAction action, const RefinementProgress& progress = {}, bool* limit_reached = nullptr);
  /// Offline only. Preview never solves or changes the active graph. Apply
  /// rebuilds from the latest graph and throws on a rejected edit.
  GraphConnectivity preview_pruning(const std::vector<SubmapRange>& ranges) const;
  void prune_submaps(const std::vector<SubmapRange>& ranges);

  virtual GraphEditState graph_edit_state() const override;
  virtual void merge_sessions(const SessionMergeOptions& options) override;

  virtual bool save(const std::string& path) override;
  bool save_snapshot(const std::string& path) override;
  virtual gtsam_points::PointCloud::Ptr export_points() override;
  std::optional<std::vector<ExportSubMap>> export_submaps() const;

  /**
   * @brief Load a mapping result from a dumped directory
   * @param path Input dump path
   */
  bool load(const std::string& path);
  const std::vector<RegistrationSession>& recordings() const { return registration_sessions; }
  std::shared_ptr<const LoopSnapshot> loop_snapshot() const;

private:
  void prepare_submap(const SubMap::Ptr& submap, const RegistrationParams& registration);

  std::shared_ptr<gtsam::NonlinearFactorGraph> create_between_factors(int current) const;
  std::shared_ptr<gtsam::NonlinearFactorGraph> create_matching_cost_factors(int current) const;
  gtsam::NonlinearFactorGraph create_overlapping_factors(
    const gtsam::Values& values, const gtsam::NonlinearFactorGraph& factors, double min_overlap, const RefinementProgress& progress) const;
  bool can_save() const;
  gtsam::NonlinearFactorGraph copy_for_trial(const gtsam::NonlinearFactorGraph& graph) const;
  TrialISAM2Build optimize_registration_trial(const CandidateGraph& edited, OptimizationState& state, const RefinementProgress& progress) const;
  void apply_registration_trial(CandidateGraph& edited, TrialISAM2Build&& trial);

  void append_gpu_matching_costs(gtsam::NonlinearFactorGraph& graph, int target, int source, const std::vector<int>& levels = {}) const;
  void append_matching_costs(gtsam::NonlinearFactorGraph& graph, const std::vector<MatchingCostRecord>& factors, int start_from_frame_id) const;
  void update_submaps();
  bool optimize_step(bool full, OptimizationState* loop = nullptr);
  void notify_graph_edit_state() const;
  void notify_candidate_graph() const;
  void rebuild_pruned_mask();
  bool is_pruned(int submap_id) const;
  int count_active_frames() const;
  gtsam::ISAM2Params create_isam2_params() const;
  CandidateGraph pruning_candidate(const std::vector<SubmapRange>& ranges) const;
  void commit_candidate(CandidateGraph& edit);
  bool try_commit_candidate();
  gtsam_points::ISAM2ResultExt update_isam2(
    const gtsam::NonlinearFactorGraph& new_factors,
    const gtsam::Values& new_values,
    const gtsam::FactorIndices& remove_factors = {},
    bool full = false,
    OptimizationState* loop = nullptr);
  gtsam_points::ISAM2ResultExt update_isam2_impl(
    const gtsam::NonlinearFactorGraph& new_factors,
    const gtsam::Values& new_values,
    const gtsam::FactorIndices& remove_factors,
    bool full);

  void recover_graph() override;
  std::pair<gtsam::NonlinearFactorGraph, gtsam::Values> recover_graph(const gtsam::NonlinearFactorGraph& graph, const gtsam::Values& values, int start_from_frame_id) const;

private:
  using Params = GlobalMappingParams;
  Params params;

  std::mt19937 mt;
  int session_id;
  GraphEditState edit_state;
  int committed_submap_count;
  std::vector<RegistrationSession> registration_sessions;
  std::vector<SubmapRange> pruned_ranges;
  std::vector<SubmapRange> pending_source_pruned_ranges;
  std::vector<uint8_t> pruned_mask;

  std::unique_ptr<IMUIntegration> imu_integration;
  std::any stream_buffer_roundrobin;
  // Pending GPU factors must be destroyed before their CUDA streams.
  std::unique_ptr<CandidateGraph> candidate;

  std::vector<SubMap::Ptr> submaps;
  std::vector<gtsam_points::PointCloud::ConstPtr> subsampled_submaps;

  std::unique_ptr<gtsam::Values> new_values;
  std::unique_ptr<gtsam::NonlinearFactorGraph> new_factors;

  std::unique_ptr<gtsam_points::ISAM2Ext> isam2;
  // Only the startup damping created by insert_submap is replaceable.
  std::weak_ptr<gtsam::NonlinearFactor> initial_pose_damping;

  std::shared_ptr<void> tbb_task_arena;
};
}  // namespace glim
