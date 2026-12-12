#pragma once

#include <any>
#include <memory>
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
  virtual GraphEditState graph_edit_state() const override;
  virtual void merge_sessions(const SessionMergeOptions& options) override;

  virtual void save(const std::string& path) override;
  virtual gtsam_points::PointCloud::Ptr export_points() override;
  std::optional<std::vector<ExportSubMap>> export_submaps() const;

  /**
   * @brief Load a mapping result from a dumped directory
   * @param path Input dump path
   */
  bool load(const std::string& path);

private:
  void prepare_submap(const SubMap::Ptr& submap, const RegistrationParams& registration);

  std::shared_ptr<gtsam::NonlinearFactorGraph> create_between_factors(int current) const;
  std::shared_ptr<gtsam::NonlinearFactorGraph> create_matching_cost_factors(int current) const;
  gtsam::NonlinearFactorGraph create_overlapping_factors(const gtsam::Values& values, const gtsam::NonlinearFactorGraph& factors, double min_overlap) const;

  void update_submaps();
  void notify_graph_edit_state() const;
  void notify_candidate_graph() const;
  void rebuild_pruned_mask();
  bool is_pruned(int submap_id) const;
  int count_active_frames() const;
  gtsam::ISAM2Params create_isam2_params() const;
  bool try_commit_candidate();
  gtsam_points::ISAM2ResultExt update_isam2(
    const gtsam::NonlinearFactorGraph& new_factors,
    const gtsam::Values& new_values,
    const gtsam::FactorIndices& remove_factors = {});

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
