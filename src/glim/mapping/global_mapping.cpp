#include <glim/mapping/global_mapping.hpp>
#include <glim/util/checked_output.hpp>
#include "loop_registration.hpp"
#include "offline_optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <spdlog/spdlog.h>
#include <boost/filesystem.hpp>

#include <gtsam/base/serialization.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PoseRotationPrior.h>
#include <gtsam/slam/PoseTranslationPrior.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>

#include <gtsam_points/config.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/types/point_cloud_gpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>
#include <gtsam_points/factors/linear_damping_factor.hpp>
#include <gtsam_points/factors/rotate_vector3_factor.hpp>
#include <gtsam_points/factors/integrated_gicp_factor.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#include <gtsam_points/optimizers/isam2_ext.hpp>
#include <gtsam_points/optimizers/isam2_ext_dummy.hpp>
#include <gtsam_points/optimizers/levenberg_marquardt_ext.hpp>
#include <gtsam_points/cuda/stream_temp_buffer_roundrobin.hpp>

#include <glim/util/config.hpp>
#include <glim/util/serialization.hpp>
#include <glim/common/imu_integration.hpp>
#include <glim/mapping/callbacks.hpp>
#include <glim/mapping/graph_edit.hpp>
#include <glim/mapping/graph_metadata.hpp>
#include <glim/mapping/loop_detection.hpp>
#include <glim/mapping/pose3_gauge_factor.hpp>
#include <glim/mapping/temporary_between_factor.hpp>

#ifdef GTSAM_USE_TBB
#include <tbb/task_arena.h>
#endif

namespace glim {

using gtsam::symbol_shorthand::B;
using gtsam::symbol_shorthand::E;
using gtsam::symbol_shorthand::V;
using gtsam::symbol_shorthand::X;

using Callbacks = GlobalMappingCallbacks;

namespace {
constexpr double offline_relinearize_threshold = 0.00015;

struct PoseChange {
  double translation = 0.0;
  double rotation = 0.0;
};

// Compare consecutive estimates, not iSAM2 deltas relative to potentially
// different linearization points. Include every active submap origin.
PoseChange log_pose_change(spdlog::logger& logger, bool full, const gtsam::Values& before, const gtsam::Values& after) {
  PoseChange change;
  int translation_id = -1;
  int rotation_id = -1;
  for (const auto& value : after) {
    const gtsam::Symbol symbol(value.key);
    if (symbol.chr() != 'x') {
      continue;
    }
    const auto delta = before.at<gtsam::Pose3>(value.key).between(value.value.cast<gtsam::Pose3>());
    const double translation = delta.translation().norm();
    const double rotation = gtsam::Rot3::Logmap(delta.rotation()).norm();
    if (!std::isfinite(translation) || !std::isfinite(rotation)) {
      throw std::runtime_error("Non-finite submap pose change");
    }
    if (translation_id < 0 || translation > change.translation) {
      change.translation = translation;
      translation_id = symbol.index();
    }
    if (rotation_id < 0 || rotation > change.rotation) {
      change.rotation = rotation;
      rotation_id = symbol.index();
    }
  }
  if (translation_id >= 0) {
    logger.info(
      "{} max translation={:.4f} mm (#{}) rotation={:.4f} mrad (#{})",
      full ? "full" : "incremental",
      change.translation * 1e3,
      translation_id,
      change.rotation * 1e3,
      rotation_id);
  }
  return change;
}

using Phase = GlobalMapping::OptimizationPhase;
using OptimizationState = GlobalMapping::OptimizationState;
constexpr int max_incremental_steps = 30;
constexpr int max_full_checks = 4;
constexpr PoseChange incremental_limit{0.5e-3, 0.05e-3};  // metres, radians
constexpr PoseChange full_check_limit{2.0e-3, 0.1e-3};

OptimizationState advance_optimization(OptimizationState state, const PoseChange& change) {
  // A full pass can change VGICP correspondences even when incremental
  // relinearization has stopped. Once verifying, stay in full mode.
  const bool verify = state.phase == Phase::VERIFY;
  const auto& limit = verify ? full_check_limit : incremental_limit;
  const bool stable = change.translation <= limit.translation && change.rotation <= limit.rotation;
  ++state.steps_in_phase;
  if (!verify) {
    return stable || state.steps_in_phase >= max_incremental_steps ? OptimizationState{Phase::VERIFY} : state;
  }
  if (stable) {
    return {};
  }
  return state.steps_in_phase >= max_full_checks ? OptimizationState{Phase::LIMIT_REACHED} : state;
}

RegistrationParams read_registration_params(const Config& config) {
  RegistrationParams p;
  p.submap_voxel_resolution = config.param<double>("global_mapping", "submap_voxel_resolution").value_or(p.submap_voxel_resolution);
  p.submap_voxel_resolution_max = config.param<double>("global_mapping", "submap_voxel_resolution_max").value_or(p.submap_voxel_resolution);
  p.submap_voxel_resolution_dmin = config.param<double>("global_mapping", "submap_voxel_resolution_dmin").value_or(p.submap_voxel_resolution_dmin);
  p.submap_voxel_resolution_dmax = config.param<double>("global_mapping", "submap_voxel_resolution_dmax").value_or(p.submap_voxel_resolution_dmax);
  p.submap_voxelmap_levels = config.param<int>("global_mapping", "submap_voxelmap_levels").value_or(p.submap_voxelmap_levels);
  p.submap_voxelmap_scaling_factor = config.param<double>("global_mapping", "submap_voxelmap_scaling_factor").value_or(p.submap_voxelmap_scaling_factor);
  p.randomsampling_rate = config.param<double>("global_mapping", "randomsampling_rate").value_or(p.randomsampling_rate);
  p.validate();
  return p;
}

RegistrationParams legacy_registration_params(const std::string& path, const RegistrationParams& fallback) {
  const boost::filesystem::path dir = boost::filesystem::path(path) / "config";
  std::string filename;
  if (boost::filesystem::is_regular_file(dir / "config.json")) {
    const Config index((dir / "config.json").string());
    filename = index.param<std::string>("global", "config_global_mapping").value_or("");
  }
  if (!filename.empty() && boost::filesystem::is_regular_file(dir / filename)) {
    return read_registration_params(Config((dir / filename).string()));
  }
  for (const auto* name : {"config_global_mapping_gpu.json", "config_global_mapping_cpu.json", "config_global_mapping.json"}) {
    if (boost::filesystem::is_regular_file(dir / name)) {
      return read_registration_params(Config((dir / name).string()));
    }
  }
  fallback.validate();
  return fallback;
}

gtsam::ISAM2UpdateParams full_update_params() {
  // force_relinearize bypasses the skip interval. forceFullSolve also selects
  // every key for relinearization in ISAM2Ext, including keys below threshold.
  gtsam::ISAM2UpdateParams update;
  update.force_relinearize = true;
  update.forceFullSolve = true;
  return update;
}

using UnsupportedLevels = std::set<std::tuple<int, int, int>>;

bool has_zero_inliers(const gtsam::NonlinearFactor& factor) {
  if (const auto vgicp = dynamic_cast<const gtsam_points::IntegratedVGICPFactor*>(&factor)) {
    return vgicp->num_inliers() == 0;
  }
#ifdef GTSAM_POINTS_USE_CUDA
  if (const auto gpu = dynamic_cast<const gtsam_points::IntegratedVGICPFactorGPU*>(&factor)) {
    return gpu->num_inliers() == 0;
  }
#endif
  return false;
}

bool is_temporary_merge(const gtsam::NonlinearFactor::shared_ptr& factor) {
  return dynamic_cast<const TemporaryBetweenFactor*>(factor.get()) != nullptr;
}

// A registration with no effective matches is still a graph edge to iSAM2.
// Verify that the final poses are connected without relying on such bridges.
bool has_merge_support(
  const gtsam::NonlinearFactorGraph& graph,
  const gtsam::Values& values,
  const std::vector<SubMap::Ptr>& submaps,
  const std::vector<gtsam_points::PointCloud::ConstPtr>& sampled) {
  gtsam::NonlinearFactorGraph trusted;
  std::map<std::pair<int, int>, gtsam_points::GaussianVoxelMap::ConstPtr> finest;
  for (const auto& factor : graph) {
    const auto edge = submap_registration_edge(factor.get());
    if (!edge || !edge->voxels || submaps.at(edge->target)->session_id == submaps.at(edge->source)->session_id) {
      // Keep each input map's internal constraints and permanent manual loops.
      trusted.push_back(factor);
      continue;
    }
    auto& level = finest[{edge->target, edge->source}];
    if (!level || edge->voxels->voxel_resolution() < level->voxel_resolution()) level = edge->voxels;
  }

  const auto anchor = select_pose_gauge_anchor_key(find_pose_gauge_anchors(trusted));
  const auto connectivity = analyze_graph_connectivity(values, trusted, anchor);
  if (connectivity.all_poses_reachable()) return true;

  // Join actual pose components, including paths through a third map. Only
  // check expensive point geometry when an edge can connect two components.
  std::vector<int> component(submaps.size(), -1);
  for (int i = 0; i < connectivity.components.size(); ++i) {
    for (const gtsam::Symbol key : connectivity.components[i]) {
      if (key.chr() == 'x') component.at(key.index()) = i;
    }
  }
  auto remaining = connectivity.pose_component_count;
  const auto node = [&](int id) {
    const auto& pose = values.at<gtsam::Pose3>(X(id));
    return LoopSnapshot::Node{-1, Eigen::Isometry3d(pose.matrix()), submaps.at(id)->frame, sampled.at(id), {}};
  };
  for (const auto& [pair, level] : finest) {
    const auto [a, b] = pair;
    if (component[a] == component[b]) continue;
    const auto target = node(a), source = node(b);
    // The last solver step can cross voxel boundaries after linearization.
    // Recount hits on the exact active level and sampled source at the estimate.
    const auto size = source.sampled->size();
    if (size < loops::min_registration_inliers) continue;
    const double overlap = gtsam_points::overlap_auto(level, source.sampled, target.pose.inverse() * source.pose);
    if (std::lround(overlap * size) < loops::min_registration_inliers) continue;
    if (!loops::check_alignment(target, source).has_geometric_support()) continue;
    if (--remaining == 1) return true;
    const int from = component[b], to = component[a];
    std::replace(component.begin(), component.end(), from, to);
  }
  return false;
}

// Record the actual target voxelmap of each live factor. Counting factors
// cannot distinguish a sparse selection such as {0, 2} from {0, 1}.
void collect_matching_costs(
  const gtsam::NonlinearFactorGraph& graph,
  const std::vector<SubMap::Ptr>& submaps,
  gtsam::NonlinearFactorGraph& serializable,
  GraphMetadata& metadata,
  bool include_gicp = true,
  UnsupportedLevels* unsupported = nullptr) {
  std::map<std::tuple<int, int, std::string>, std::vector<int>> edges;
  for (const auto& factor : graph) {
    if (!factor) {
      continue;
    }
    std::string type;
    const gtsam_points::GaussianVoxelMap* target = nullptr;
    if (const auto vgicp = dynamic_cast<const gtsam_points::IntegratedVGICPFactor*>(factor.get())) {
      type = "vgicp";
      target = vgicp->get_target().get();
#ifdef GTSAM_POINTS_USE_CUDA
    } else if (const auto gpu = dynamic_cast<const gtsam_points::IntegratedVGICPFactorGPU*>(factor.get())) {
      type = "vgicp_gpu";
      target = gpu->get_target().get();
#endif
    } else if (include_gicp && dynamic_cast<const gtsam_points::IntegratedGICPFactor*>(factor.get())) {
      type = "gicp";
    } else {
      serializable.push_back(factor);
      continue;
    }
    const int first = gtsam::Symbol(factor->keys().at(0)).index();
    const int second = gtsam::Symbol(factor->keys().at(1)).index();
    auto& levels = edges[{first, second, type}];
    if (target) {
      const auto& pyramid = submaps.at(first)->voxelmaps;
      const auto it = std::find_if(pyramid.begin(), pyramid.end(), [target](const auto& map) { return map.get() == target; });
      if (it == pyramid.end()) {
        throw std::runtime_error("VGICP target does not belong to the submap pyramid");
      }
      levels.push_back(std::distance(pyramid.begin(), it));
      if (unsupported && has_zero_inliers(*factor)) {
        unsupported->emplace(first, second, levels.back());
      }
    }
  }
  for (auto& [key, levels] : edges) {
    const auto& [first, second, type] = key;
    std::sort(levels.begin(), levels.end());
    levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
    metadata.matching_cost_factors.push_back({type, first, second, std::move(levels)});
  }
}
}  // namespace

GlobalMappingParams::GlobalMappingParams() {
  Config config(GlobalConfig::get_config_path("config_global_mapping"));

  enable_imu = config.param<bool>("global_mapping", "enable_imu", true);
  enable_optimization = config.param<bool>("global_mapping", "enable_optimization", true);
  enable_gravity_factor = config.param<bool>("global_mapping", "enable_gravity_factor").value_or(true);
  gravity_factor_sigma = config.param<double>("global_mapping", "gravity_factor_sigma").value_or(0.0005);

  enable_between_factors = config.param<bool>("global_mapping", "create_between_factors", false);
  between_registration_type = config.param<std::string>("global_mapping", "between_registration_type", "GICP");
  registration_error_factor_type = config.param<std::string>("global_mapping", "registration_error_factor_type", "VGICP");
  static_cast<RegistrationParams&>(*this) = read_registration_params(config);
  max_implicit_loop_distance = config.param<double>("global_mapping", "max_implicit_loop_distance", 100.0);
  min_implicit_loop_overlap = config.param<double>("global_mapping", "min_implicit_loop_overlap", 0.1);

  enable_gpu = registration_error_factor_type.find("GPU") != std::string::npos;

  use_isam2_dogleg = config.param<bool>("global_mapping", "use_isam2_dogleg", false);
  isam2_relinearize_skip = config.param<int>("global_mapping", "isam2_relinearize_skip", 1);
  isam2_relinearize_thresh = config.param<double>("global_mapping", "isam2_relinearize_thresh", 0.1);

  init_pose_damping_scale = config.param<double>("global_mapping", "init_pose_damping_scale", 1e10);
}

GlobalMappingParams::~GlobalMappingParams() {}

GlobalMapping::GlobalMapping(const GlobalMappingParams& params) : params(params) {
  if (params.enable_gravity_factor && (!std::isfinite(params.gravity_factor_sigma) || params.gravity_factor_sigma <= 0.0)) {
    throw std::invalid_argument("global_mapping.gravity_factor_sigma must be finite and positive (radians)");
  }
#ifndef GTSAM_POINTS_USE_CUDA
  if (params.enable_gpu) {
    logger->error("GPU-based factors cannot be used because GLIM is built without GPU option!!");
  }
#endif

  session_id = 0;
  edit_state = GraphEditState::IDLE;
  committed_submap_count = 0;
  imu_integration.reset(new IMUIntegration);

  new_values.reset(new gtsam::Values);
  new_factors.reset(new gtsam::NonlinearFactorGraph);

  const auto isam2_params = create_isam2_params();

  if (params.enable_optimization) {
    isam2 = make_global_optimizer(isam2_params, params.offline);
  } else {
    isam2.reset(new gtsam_points::ISAM2ExtDummy(isam2_params));
  }

#ifdef GTSAM_POINTS_USE_CUDA
  stream_buffer_roundrobin = std::make_shared<gtsam_points::StreamTempBufferRoundRobin>(64);
#endif

#ifdef GTSAM_USE_TBB
  tbb_task_arena = std::make_shared<tbb::task_arena>(1);
#endif
}

GlobalMapping::~GlobalMapping() {}

void GlobalMapping::insert_imu(const double stamp, const Eigen::Vector3d& linear_acc, const Eigen::Vector3d& angular_vel) {
  Callbacks::on_insert_imu(stamp, linear_acc, angular_vel);
  if (params.enable_imu) {
    imu_integration->insert_imu(stamp, linear_acc, angular_vel);
  }
}

void GlobalMapping::insert_submap(const SubMap::Ptr& submap) {
  if (edit_state != GraphEditState::IDLE) {
    logger->warn("cannot insert a submap while graph editing is in progress");
    return;
  }

  logger->debug("insert_submap id={} |frame|={}", submap->id, submap->frame->size());

  const int current = submaps.size();
  const int last = current - 1;
  if (registration_sessions.empty()) {
    params.validate();
    registration_sessions.push_back({{current, current}, params});
  }
  auto& session = registration_sessions.back();
  session.range.last = current;
  prepare_submap(submap, session.params);
  // A map loaded on top of a live session needs a distinct session ID in the viewer.
  session_id = std::max(session_id, submap->session_id + 1);

  gtsam::Pose3 current_T_world_submap = gtsam::Pose3::Identity();
  gtsam::Pose3 last_T_world_submap = gtsam::Pose3::Identity();

  if (current != 0) {
    if (isam2->valueExists(X(last))) {
      last_T_world_submap = isam2->calculateEstimate<gtsam::Pose3>(X(last));
    } else {
      last_T_world_submap = new_values->at<gtsam::Pose3>(X(last));
    }

    const Eigen::Isometry3d T_origin0_endpointR0 = submaps[last]->T_origin_endpoint_R;
    const Eigen::Isometry3d T_origin1_endpointL1 = submaps[current]->T_origin_endpoint_L;
    const Eigen::Isometry3d T_endpointR0_endpointL1 = submaps[last]->odom_frames.back()->T_world_sensor().inverse() * submaps[current]->odom_frames.front()->T_world_sensor();
    const Eigen::Isometry3d T_origin0_origin1 = T_origin0_endpointR0 * T_endpointR0_endpointL1 * T_origin1_endpointL1.inverse();

    current_T_world_submap = last_T_world_submap * gtsam::Pose3(T_origin0_origin1.matrix());
  } else {
    current_T_world_submap = gtsam::Pose3(submap->T_world_origin.matrix());
  }

  new_values->insert(X(current), current_T_world_submap);
  submap->T_world_origin = Eigen::Isometry3d(current_T_world_submap.matrix());

  Callbacks::on_insert_submap(submap);

  submap->drop_frame_points();

  // Release tilt only in the update that adds the first valid gravity factor.
  gtsam::Pose3AttitudeFactor::shared_ptr gravity_factor;
  if (params.enable_gravity_factor && params.enable_optimization && submap->gravity) {
    const auto& local_down = submap->gravity->direction;
    const Eigen::Vector3d world_down = submap->T_world_origin.linear() * local_down;
    if (world_down.allFinite() && std::abs(world_down.norm() - 1.0) < 1e-4 && world_down.z() < 0.0) {
      const auto noise = gtsam::noiseModel::Isotropic::Sigma(2, params.gravity_factor_sigma);
      gravity_factor = gtsam::make_shared<gtsam::Pose3AttitudeFactor>(X(current), gtsam::Unit3(0, 0, -1), noise, gtsam::Unit3(local_down));
    } else {
      logger->warn("Skipping invalid or inverted gravity direction for submap {}", current);
    }
  }

  gtsam::FactorIndices remove_factors;
  if (current == 0 && !gravity_factor) {
    auto damping = gtsam::make_shared<gtsam_points::LinearDampingFactor>(X(0), 6, params.init_pose_damping_scale);
    initial_pose_damping = damping;
    new_factors->push_back(damping);
    logger->info("No initial gravity factor, using six-axis pose damping");
  }
  if (current > 0) {
    new_factors->add(*create_between_factors(current));
    new_factors->add(*create_matching_cost_factors(current));
  }
  if (gravity_factor) {
    if (const auto damping = initial_pose_damping.lock()) {
      // Look up the exact factor, since callbacks can change the insertion order.
      const auto& graph = isam2->getFactorsUnsafe();
      const auto it = std::find(graph.begin(), graph.end(), damping);
      if (it != graph.end()) {
        remove_factors.push_back(std::distance(graph.begin(), it));
      }
    }
    if (current == 0 || !remove_factors.empty()) {
      const auto reference = current == 0 ? current_T_world_submap : isam2->calculateEstimate<gtsam::Pose3>(X(0));
      new_factors->emplace_shared<Pose3GaugeFactor>(X(0), reference, gtsam::noiseModel::Isotropic::Precision(4, params.init_pose_damping_scale));
      logger->info("Anchoring first submap position and heading, using gravity for tilt from submap {}", current);
    }
    new_factors->push_back(gravity_factor);
  }

  if (params.enable_imu) {
    logger->debug("create IMU factor");
    if (submap->odom_frames.front()->frame_id != FrameID::IMU) {
      logger->warn("odom frames are not estimated in the IMU frame while global mapping requires IMU estimation");
    }

    const gtsam::imuBias::ConstantBias imu_biasL(submap->frames.front()->imu_bias);
    const gtsam::imuBias::ConstantBias imu_biasR(submap->frames.back()->imu_bias);
    const auto [v_origin_imuL, v_origin_imuR] = submap->endpoint_velocities_in_origin();

    const auto prior_noise3 = gtsam::noiseModel::Isotropic::Precision(3, 1e6);
    const auto prior_noise6 = gtsam::noiseModel::Isotropic::Precision(6, 1e6);

    if (current > 0) {
      new_values->insert(E(current * 2), gtsam::Pose3((submap->T_world_origin * submap->T_origin_endpoint_L).matrix()));
      new_values->insert(V(current * 2), current_T_world_submap.rotation().rotate(v_origin_imuL));
      new_values->insert(B(current * 2), imu_biasL);

      new_factors->emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(current), E(current * 2), gtsam::Pose3(submap->T_origin_endpoint_L.matrix()), prior_noise6);
      new_factors->emplace_shared<gtsam_points::RotateVector3Factor>(X(current), V(current * 2), v_origin_imuL, prior_noise3);
      new_factors->emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(B(current * 2), imu_biasL, prior_noise6);
      new_factors->emplace_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(B(current * 2), B(current * 2 + 1), gtsam::imuBias::ConstantBias(), prior_noise6);
    }

    new_values->insert(E(current * 2 + 1), gtsam::Pose3((submap->T_world_origin * submap->T_origin_endpoint_R).matrix()));
    new_values->insert(V(current * 2 + 1), current_T_world_submap.rotation().rotate(v_origin_imuR));
    new_values->insert(B(current * 2 + 1), imu_biasR);

    new_factors->emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(current), E(current * 2 + 1), gtsam::Pose3(submap->T_origin_endpoint_R.matrix()), prior_noise6);
    new_factors->emplace_shared<gtsam_points::RotateVector3Factor>(X(current), V(current * 2 + 1), v_origin_imuR, prior_noise3);
    new_factors->emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(B(current * 2 + 1), imu_biasR, prior_noise6);

    if (current != 0) {
      const double stampL = submaps[last]->frames.back()->stamp;
      const double stampR = submaps[current]->frames.front()->stamp;

      const int num_integrated = imu_integration->integrate_imu_for_factor(stampL, stampR, imu_biasL);

      if (num_integrated < 2) {
        logger->warn("insufficient IMU data between submaps (global_mapping)!!");
        new_factors->emplace_shared<gtsam::BetweenFactor<gtsam::Vector3>>(V(last * 2 + 1), V(current * 2), gtsam::Vector3::Zero(), gtsam::noiseModel::Isotropic::Precision(3, 1.0));
      } else {
        new_factors
          ->emplace_shared<gtsam::ImuFactor>(E(last * 2 + 1), V(last * 2 + 1), E(current * 2), V(current * 2), B(last * 2 + 1), imu_integration->integrated_measurements());
      }
    }
  }

  logger->debug("|new_factors|={} |new_values|={}", new_factors->size(), new_values->size());

  Callbacks::on_smoother_update(*isam2, *new_factors, *new_values);
  auto result = update_isam2(*new_factors, *new_values, remove_factors);
  if (!remove_factors.empty()) {
    initial_pose_damping.reset();
  }
  Callbacks::on_smoother_update_result(*isam2, result);

  new_values.reset(new gtsam::Values);
  new_factors.reset(new gtsam::NonlinearFactorGraph);

  update_submaps();
  committed_submap_count = submaps.size();
  Callbacks::on_update_submaps(submaps);
}

void GlobalMapping::prepare_submap(const SubMap::Ptr& submap, const RegistrationParams& registration) {
  submap->voxelmaps.clear();

  // Adaptively determine the voxel resolution based on the median distance
  const int max_scan_count = 256;
  const double dist_median = gtsam_points::median_distance(submap->frame, max_scan_count);
  const auto dmin = registration.submap_voxel_resolution_dmin;
  const double p = std::clamp((dist_median - dmin) / (registration.submap_voxel_resolution_dmax - dmin), 0.0, 1.0);
  const double base_resolution = registration.submap_voxel_resolution + p * (registration.submap_voxel_resolution_max - registration.submap_voxel_resolution);

  // Create frame and voxelmaps
  gtsam_points::PointCloud::ConstPtr subsampled_submap;
  if (registration.randomsampling_rate > 0.99) {
    subsampled_submap = submap->frame;
  } else {
    subsampled_submap = gtsam_points::random_sampling(submap->frame, registration.randomsampling_rate, mt);
  }

#ifdef GTSAM_POINTS_USE_CUDA
  if (params.enable_gpu && !submap->frame->points_gpu) {
    submap->frame = gtsam_points::PointCloudGPU::clone(*submap->frame);
  }

  if (params.enable_gpu) {
    if (registration.randomsampling_rate > 0.99) {
      subsampled_submap = submap->frame;
    } else {
      subsampled_submap = gtsam_points::PointCloudGPU::clone(*subsampled_submap);
    }

    for (int i = 0; i < registration.submap_voxelmap_levels; i++) {
      const double resolution = base_resolution * std::pow(registration.submap_voxelmap_scaling_factor, i);
      auto voxelmap = std::make_shared<gtsam_points::GaussianVoxelMapGPU>(resolution);
      voxelmap->insert(*submap->frame);
      submap->voxelmaps.push_back(voxelmap);
    }
  }
#endif

  if (submap->voxelmaps.empty()) {
    for (int i = 0; i < registration.submap_voxelmap_levels; i++) {
      const double resolution = base_resolution * std::pow(registration.submap_voxelmap_scaling_factor, i);
      auto voxelmap = std::make_shared<gtsam_points::GaussianVoxelMapCPU>(resolution);
      voxelmap->insert(*subsampled_submap);
      submap->voxelmaps.push_back(voxelmap);
    }
  }

  submaps.push_back(submap);
  subsampled_submaps.push_back(subsampled_submap);
  pruned_mask.resize(submaps.size(), 0);
}

void GlobalMapping::find_overlapping_submaps(double min_overlap) {
  find_overlapping_submaps(min_overlap, {});
}

std::optional<GlobalMapping::OptimizationPhase> GlobalMapping::find_overlapping_submaps(
  double min_overlap, const RefinementProgress& progress, std::size_t* found) {
  if (found) *found = 0;
  if (edit_state == GraphEditState::SESSION_MERGE_PENDING) {
    logger->warn("cannot find overlapping submaps before the pending session merge is created");
    return {};
  }

  if (progress) progress(0, 0, "Preparing overlap search");
  auto factors = edit_state == GraphEditState::CANDIDATE_EDITING
                   ? create_overlapping_factors(candidate->values, candidate->factors, min_overlap, progress)
                   : create_overlapping_factors(isam2->calculateEstimate(), isam2->getFactorsUnsafe(), min_overlap, progress);
  if (found) *found = factors.size();
  logger->info("new overlapping {} factors found", factors.size());
  if (progress && !factors.empty()) progress(0, 0, "Applying " + std::to_string(factors.size()) + " overlap factors");
  add_graph_factors(factors);

  // Retry even without new overlaps: a manual loop may now connect the maps.
  if (edit_state != GraphEditState::IDLE) return {};
  const auto& graph = isam2->getFactorsUnsafe();
  const auto count = std::count_if(graph.begin(), graph.end(), is_temporary_merge);
  if (!count) return {};
  if (!params.enable_optimization) {
    logger->warn("Keeping {} temporary merge constraints (optimization disabled)", count);
    return {};
  }

  CandidateGraph edited;
  TrialISAM2Build trial;
  OptimizationState state{Phase::INCREMENTAL};
  try {
    // Keep new overlaps on the live graph even if removing the merges fails.
    if (progress) progress(0, 0, "Preparing merge trial");
    edited.values = isam2->calculateEstimate();
    edited.factors = copy_for_trial(graph);
    auto& trial_factors = edited.factors;
    trial_factors.erase(std::remove_if(trial_factors.begin(), trial_factors.end(), is_temporary_merge), trial_factors.end());
    trial = optimize_registration_trial(edited, state, progress);
    if (progress) progress(0, 0, "Checking merge support");
    if (!has_merge_support(trial_factors, trial.estimate, submaps, subsampled_submaps)) {
      throw std::runtime_error("insufficient fine registration support between sessions");
    }
  } catch (const std::exception& e) {
    logger->warn("Keeping all {} temporary merge constraints: {}. Add loop closures or adjust alignment and retry Find overlapping submaps.", count, e.what());
    return {};
  }

  if (progress) progress(0, 0, "Applying merge");
  apply_registration_trial(edited, std::move(trial));
  logger->info("Removed all {} temporary merge constraints", count);
  if (state.phase == Phase::LIMIT_REACHED) {
    logger->warn("Merge applied without convergence after {} full checks", max_full_checks);
  }
  return state.phase;
}

gtsam::NonlinearFactorGraph GlobalMapping::create_overlapping_factors(
  const gtsam::Values& values, const gtsam::NonlinearFactorGraph& factors, double min_overlap, const RefinementProgress& progress) const {
  gtsam::NonlinearFactorGraph overlapping_factors;
  if (submaps.empty()) {
    return overlapping_factors;
  }

  std::unordered_set<Eigen::Vector3i, gtsam_points::Vector3iHash> existing_factor_pairs;
  for (const auto& factor : factors) {
    const auto edge = submap_registration_edge(factor.get());
    if (!edge) continue;
    const auto [first, second] = std::minmax(edge->target, edge->source);
    existing_factor_pairs.emplace(first, second, 0);
  }

  const auto report_scan = [&](int scanned) {
    if (progress) progress(scanned, submaps.size(), "Scanning submaps  " + std::to_string(scanned) + " / " + std::to_string(submaps.size()));
  };
  double squared_max_implicit_loop_distance = params.max_implicit_loop_distance * params.max_implicit_loop_distance;
  for (int i = 0; i < submaps.size(); i++) {
    report_scan(i);
    if (!values.exists(X(i))) {
      continue;
    }

    for (int j = i + 1; j < submaps.size(); j++) {
      if (!values.exists(X(j))) {
        continue;
      }
      if (existing_factor_pairs.count(Eigen::Vector3i(i, j, 0))) {
        continue;
      }

      const gtsam::Pose3 delta_pose = values.at<gtsam::Pose3>(X(i)).between(values.at<gtsam::Pose3>(X(j)));
      const Eigen::Isometry3d delta(delta_pose.matrix());
      const double squared_dist = delta.translation().squaredNorm();
      if (squared_dist > squared_max_implicit_loop_distance) {
        continue;
      }

      const double overlap = gtsam_points::overlap_auto(submaps[i]->voxelmaps.back(), subsampled_submaps[j], delta);
      if (overlap < min_overlap) {
        continue;
      }

      if (false) {
      }
#ifdef GTSAM_POINTS_USE_CUDA
      else if (std::dynamic_pointer_cast<gtsam_points::GaussianVoxelMapGPU>(submaps[i]->voxelmaps.back()) && subsampled_submaps[j]->points_gpu) {
        append_gpu_matching_costs(overlapping_factors, i, j);
      }
#endif
      else {
        for (const auto& voxelmap : submaps[i]->voxelmaps) {
          overlapping_factors.emplace_shared<gtsam_points::IntegratedVGICPFactor>(X(i), X(j), voxelmap, subsampled_submaps[j]);
        }
      }
    }
  }

  report_scan(submaps.size());
  return overlapping_factors;
}

#ifdef GTSAM_POINTS_USE_CUDA
void GlobalMapping::append_gpu_matching_costs(gtsam::NonlinearFactorGraph& graph, int target, int source, const std::vector<int>& levels) const {
  const auto [stream, buffer] = std::any_cast<std::shared_ptr<gtsam_points::StreamTempBufferRoundRobin>>(stream_buffer_roundrobin)->get_stream_buffer();
  const auto& pyramid = submaps[target]->voxelmaps;
  // Global factors live for the entire session. Generate source indices on
  // demand, including when rebuilding a saved graph or adding overlap edges.
  for (size_t i = 0; i < (levels.empty() ? pyramid.size() : levels.size()); ++i) {
    const auto& voxelmap = pyramid.at(levels.empty() ? i : levels[i]);
    auto factor = gtsam::make_shared<gtsam_points::IntegratedVGICPFactorGPU>(X(target), X(source), voxelmap, subsampled_submaps[source], stream, buffer);
    factor->disable_inlier_cache();
    graph.push_back(factor);
  }
}
#endif

void GlobalMapping::append_matching_costs(
  gtsam::NonlinearFactorGraph& graph,
  const std::vector<MatchingCostRecord>& matching_cost_factors,
  int start_from_frame_id) const {
  for (const auto& factor : matching_cost_factors) {
    const auto& type = factor.type;
    const auto first = factor.first + start_from_frame_id;
    const auto second = factor.second + start_from_frame_id;

    if (type == "gicp") {
      graph.emplace_shared<gtsam_points::IntegratedGICPFactor>(X(first), X(second), submaps[first]->frame, submaps[second]->frame);
    } else if (type == "vgicp" || type == "vgicp_gpu") {
      const auto& pyramid = submaps[first]->voxelmaps;
      auto levels = factor.levels;
      if (levels.empty()) {
        levels.resize(pyramid.size());
        std::iota(levels.begin(), levels.end(), 0);
      }
      if (params.enable_gpu) {
#ifdef GTSAM_POINTS_USE_CUDA
        append_gpu_matching_costs(graph, first, second, levels);
#else
        logger->warn("GPU is enabled but gtsam_points was built without CUDA!!");
#endif
      } else {
        for (int level : levels) {
          graph.emplace_shared<gtsam_points::IntegratedVGICPFactor>(X(first), X(second), pyramid.at(level), subsampled_submaps[second]);
        }
      }
    } else {
      logger->warn("unsupported matching cost factor type ({})", type);
    }
  }
}

gtsam::NonlinearFactorGraph GlobalMapping::copy_for_trial(const gtsam::NonlinearFactorGraph& graph) const {
  // Give the trial solver independent correspondence caches while keeping
  // the map's GPU stream pool and the exact active VGICP levels.
  GraphMetadata metadata;
  gtsam::NonlinearFactorGraph factors;
  collect_matching_costs(graph, submaps, factors, metadata, false);
  for (auto& factor : factors) {
    if (dynamic_cast<const gtsam_points::IntegratedGICPFactor*>(factor.get())) factor = factor->clone();
  }
  append_matching_costs(factors, metadata.matching_cost_factors, 0);
  return factors;
}

TrialISAM2Build GlobalMapping::optimize_registration_trial(const CandidateGraph& edited, OptimizationState& state, const RefinementProgress& progress) const {
  TrialISAM2Build trial;
  constexpr int total = 1 + max_incremental_steps + max_full_checks;
  const auto run_trial = [&] {
    trial = build_trial_isam2(edited.factors, edited.values, create_isam2_params(), params.offline);
    log_pose_change(*logger, false, edited.values, trial.estimate);
    int step = 0;
    while (state.running()) {
      const bool verify = state.phase == Phase::VERIFY;
      ++step;
      if (progress) {
        const auto label = verify ? "Full check " : "Incremental optimization ";
        progress(step, total, label + std::to_string(state.steps_in_phase + 1) + "/" + std::to_string(verify ? max_full_checks : max_incremental_steps));
      }
      trial.update_result = verify ? trial.optimizer->update({}, {}, full_update_params()) : trial.optimizer->update();
      auto next = trial.optimizer->calculateEstimate();
      const auto change = log_pose_change(*logger, verify, trial.estimate, next);
      trial.estimate = std::move(next);
      state = advance_optimization(state, change);
    }
  };
#ifdef GTSAM_USE_TBB
  static_cast<tbb::task_arena*>(tbb_task_arena.get())->execute(run_trial);
#else
  run_trial();
#endif
  // The iteration limit only stops the solver. Both outcomes must still
  // pass the same validity checks before the live graph can be replaced.
  if (!trial.optimizer->getDelta().vector().allFinite()) {
    throw std::runtime_error("Non-finite registration update");
  }
  return trial;
}

void GlobalMapping::apply_registration_trial(CandidateGraph& edited, TrialISAM2Build&& trial) {
  edited.values = std::move(trial.estimate);
  isam2 = std::move(trial.optimizer);
  update_submaps();
  Callbacks::on_candidate_graph_updated(edited);
  Callbacks::on_smoother_update_result(*isam2, trial.update_result);
  Callbacks::on_update_submaps(submaps);
}

std::size_t GlobalMapping::change_registration_levels(RegistrationAction action, const RefinementProgress& progress, bool* limit_reached) {
  if (limit_reached) {
    *limit_reached = false;
  }
  if (!can_refine() || edit_state != GraphEditState::IDLE || isam2->getLinearizationPoint().empty() || !new_factors->empty() || !new_values->empty()) {
    throw std::logic_error("Registration refinement requires an idle offline map with optimization enabled");
  }

  const bool refine = action == RegistrationAction::REFINE;
  constexpr int total = 1 + max_incremental_steps + max_full_checks;
  if (progress) {
    progress(0, total, "Preparing registration factors");
  }
  CandidateGraph edited;
  GraphMetadata metadata;
  // Keep all non-VGICP factors, including user closures and GICP, as-is.
  UnsupportedLevels unsupported;
  std::set<std::pair<int, int>> reduced_pairs;
  collect_matching_costs(isam2->getFactorsUnsafe(), submaps, edited.factors, metadata, false, refine ? &unsupported : nullptr);
  std::size_t changed = 0;
  for (auto& edge : metadata.matching_cost_factors) {
    const auto& pyramid = submaps.at(edge.first)->voxelmaps;
    const auto resolution = [&](int level) { return pyramid.at(level)->voxel_resolution(); };
    // Sparse edges may lack level zero. Never delete the last constraint on a pair.
    const int finest = *std::min_element(edge.levels.begin(), edge.levels.end(), [&](int a, int b) { return resolution(a) < resolution(b); });
    if (refine) {
      if (edge.levels.size() == 1) {
        continue;
      }
      if (unsupported.count({edge.first, edge.second, finest})) {
        logger->info("Keeping coarse levels on {} -> {} (no fine inliers)", edge.first, edge.second);
        continue;
      }
      reduced_pairs.emplace(edge.first, edge.second);
      changed += edge.levels.size() - 1;
      edge.levels = {finest};
    } else {
      // Restore the target's own pyramid, including after a merge or reload.
      for (int level = 0; level < pyramid.size(); ++level) {
        if (resolution(level) > resolution(finest) && std::find(edge.levels.begin(), edge.levels.end(), level) == edge.levels.end()) {
          edge.levels.push_back(level);
          ++changed;
        }
      }
      std::sort(edge.levels.begin(), edge.levels.end());
    }
  }
  if (!changed) {
    return 0;
  }

  // Fresh VGICP factors isolate mutable correspondence caches from the live solver.
  append_matching_costs(edited.factors, metadata.matching_cost_factors, 0);
  edited.values = isam2->calculateEstimate();
  OptimizationState state{Phase::INCREMENTAL};
  auto trial = optimize_registration_trial(edited, state, progress);
  // Verify the rebuilt factors too. A Between factor can keep the graph
  // connected even if a previously supported fine registration loses all hits.
  if (refine) {
    for (const auto& factor : trial.optimizer->getFactorsUnsafe()) {
      if (factor && has_zero_inliers(*factor)) {
        const int first = gtsam::Symbol(factor->keys().at(0)).index();
        const int second = gtsam::Symbol(factor->keys().at(1)).index();
        if (reduced_pairs.count({first, second})) {
          throw std::runtime_error("Lost all fine matches on " + std::to_string(first) + " -> " + std::to_string(second) + ". The original map is unchanged.");
        }
      }
    }
  }
  if (progress) {
    progress(total, total, "Applying registration factors");
  }
  apply_registration_trial(edited, std::move(trial));
  logger->info("{} {} coarse VGICP factors", refine ? "removed" : "restored", changed);
  if (state.phase == Phase::LIMIT_REACHED) {
    logger->warn("{} applied without convergence after {} full checks", refine ? "Refine" : "Restore coarse", max_full_checks);
    if (limit_reached) {
      *limit_reached = true;
    }
  }
  return changed;
}

void GlobalMapping::add_graph_factors(const gtsam::NonlinearFactorGraph& factors) {
  if (factors.empty()) {
    return;
  }

  if (edit_state == GraphEditState::SESSION_MERGE_PENDING) {
    logger->warn("cannot add graph factors before the pending session merge is created");
    return;
  }

  if (edit_state == GraphEditState::CANDIDATE_EDITING) {
    try {
      append_candidate_factors(*candidate, factors);
      try_commit_candidate();
    } catch (const std::exception& e) {
      candidate->diagnostic = e.what();
      notify_candidate_graph();
      logger->error("failed to add factors to candidate: {}", e.what());
    }
    return;
  }

  gtsam::NonlinearFactorGraph added_factors = factors;
  gtsam::Values added_values;
  Callbacks::on_smoother_update(*isam2, added_factors, added_values);
  auto result = update_isam2(added_factors, added_values);
  Callbacks::on_smoother_update_result(*isam2, result);

  update_submaps();
  Callbacks::on_update_submaps(submaps);
}

void GlobalMapping::optimize() {
  optimize_step(params.offline);
}

void GlobalMapping::optimize_incremental() {
  optimize_step(false);
}

GlobalMapping::OptimizationState GlobalMapping::optimize_continuous_step(OptimizationState state) {
  if (!state.running() || !params.offline || !params.enable_optimization || edit_state != GraphEditState::IDLE || isam2->getLinearizationPoint().empty()) {
    return {};
  }

  const bool verify = state.phase == Phase::VERIFY;
  if (!optimize_step(verify, &state)) {
    logger->error("Stopping continuous optimization after a failed update");
    return {};
  }
  if (state.phase == Phase::LIMIT_REACHED) {
    logger->warn("Continuous optimization stopped without convergence after {} full checks", max_full_checks);
  } else if (!state.running()) {
    logger->info("Continuous optimization converged after full verification");
  }
  return state;
}

bool GlobalMapping::optimize_step(bool full, OptimizationState* loop) {
  if (edit_state != GraphEditState::IDLE) {
    logger->warn("cannot optimize while graph editing is in progress");
    return false;
  }

  // The offline solver keeps estimates without retaining a Bayes tree.
  if (!params.enable_optimization || isam2->getLinearizationPoint().empty()) {
    return false;
  }

  logger->debug("|new_factors|={} |new_values|={}", new_factors->size(), new_values->size());

  Callbacks::on_smoother_update(*isam2, *new_factors, *new_values);
  auto result = update_isam2(*new_factors, *new_values, {}, full, loop);

  new_factors.reset(new gtsam::NonlinearFactorGraph);
  new_values.reset(new gtsam::Values);

  Callbacks::on_smoother_update_result(*isam2, result);

  update_submaps();
  Callbacks::on_update_submaps(submaps);
  return result.num_values > 0;
}

GraphEditState GlobalMapping::graph_edit_state() const {
  return edit_state;
}

void GlobalMapping::notify_graph_edit_state() const {
  auto unavailable_ranges = union_submap_ranges(pruned_ranges, pending_source_pruned_ranges);
  if (candidate) {
    unavailable_ranges = union_submap_ranges(unavailable_ranges, candidate->applied_prune_ranges);
  }
  const auto unavailable_mask = submap_ranges_to_mask(unavailable_ranges, submaps.size());
  Callbacks::on_graph_edit_state_changed(edit_state, unavailable_mask);
}

void GlobalMapping::notify_candidate_graph() const {
  Callbacks::on_candidate_graph_updated(*candidate);
}

void GlobalMapping::merge_sessions(const SessionMergeOptions& options) {
  if (edit_state != GraphEditState::SESSION_MERGE_PENDING) {
    logger->warn("cannot merge sessions without a pending source session");
    return;
  }

  try {
    // iSAM2 keeps a null slot after replacing the startup damping. Compact
    // the snapshot without changing the live optimizer's factor indices.
    const auto target_factors = filter_factors_by_keys(isam2->getFactorsUnsafe(), {});
    auto next_candidate =
      build_session_merge_candidate(target_factors, isam2->calculateEstimate(), *new_factors, *new_values, committed_submap_count, submaps.size(), options, registration_sessions);

    candidate = std::make_unique<CandidateGraph>(std::move(next_candidate));
    logger->info(
      "session merge candidate: pruned {} submap(s), resulting in {} orphaned subgraph(s)",
      count_submaps(candidate->applied_prune_ranges),
      candidate->connectivity.orphaned_subgraph_count());
    edit_state = GraphEditState::CANDIDATE_EDITING;
    new_factors->resize(0);
    new_values->clear();
    notify_graph_edit_state();
  } catch (const std::exception& e) {
    logger->error("failed to build session merge candidate: {}", e.what());
    notify_graph_edit_state();
    return;
  }

  try_commit_candidate();
}

CandidateGraph GlobalMapping::pruning_candidate(const std::vector<SubmapRange>& ranges) const {
  if (!params.offline || edit_state != GraphEditState::IDLE || submaps.empty() || !new_factors->empty() || !new_values->empty()) {
    throw std::logic_error("Pruning requires an idle offline map.");
  }
  return build_pruning_candidate(isam2->getFactorsUnsafe(), isam2->calculateEstimate(), submaps.size(), ranges);
}

GraphConnectivity GlobalMapping::preview_pruning(const std::vector<SubmapRange>& ranges) const {
  return pruning_candidate(ranges).connectivity;
}

void GlobalMapping::prune_submaps(const std::vector<SubmapRange>& ranges) {
  // Never put the single-map edit in CANDIDATE_EDITING. The user can still
  // edit the original graph and retry with the same ranges after a failure.
  auto edit = pruning_candidate(ranges);
  if (!edit.connectivity.all_poses_reachable()) {
    throw std::invalid_argument(edit.diagnostic);
  }

  edit.factors = copy_for_trial(edit.factors);
  try {
    commit_candidate(edit);
  } catch (const gtsam::IndeterminantLinearSystemException& e) {
    const gtsam::Symbol key(e.nearbyVariable());
    std::string nearby = gtsam::DefaultKeyFormatter(e.nearbyVariable());
    if (key.chr() == 'x') nearby = "submap #" + std::to_string(key.index());
    if (key.chr() == 'e' || key.chr() == 'v' || key.chr() == 'b') nearby = "submap #" + std::to_string(key.index() / 2);
    throw std::runtime_error("Graph is underconstrained near " + nearby + ". Adjust the ranges or add loop closures.");
  }
}

void GlobalMapping::commit_candidate(CandidateGraph& edit) {
  auto next_ranges = union_submap_ranges(pruned_ranges, edit.applied_prune_ranges);
  next_ranges = union_submap_ranges(next_ranges, pending_source_pruned_ranges);
  auto next_mask = submap_ranges_to_mask(next_ranges, submaps.size());

  TrialISAM2Build trial;
  const auto solve = [&] { trial = build_trial_isam2(edit.factors, edit.values, create_isam2_params(), params.offline); };
#ifdef GTSAM_USE_TBB
  static_cast<tbb::task_arena*>(tbb_task_arena.get())->execute(solve);
#else
  solve();
#endif
  if (!trial.optimizer->getDelta().vector().allFinite()) {
    throw std::runtime_error("Non-finite graph update.");
  }
  if (params.enable_optimization) {
    if (params.offline) log_pose_change(*logger, false, edit.values, trial.estimate);
    edit.values = std::move(trial.estimate);
  } else {
    trial.optimizer = std::make_unique<gtsam_points::ISAM2ExtDummy>(create_isam2_params());
    trial.update_result = trial.optimizer->update(edit.factors, edit.values);
  }

  // All validation and optimizer construction must succeed before publishing
  // either the new graph or the archived ID mask.
  isam2 = std::move(trial.optimizer);
  committed_submap_count = submaps.size();
  pruned_ranges = std::move(next_ranges);
  pruned_mask = std::move(next_mask);
  pending_source_pruned_ranges.clear();
  edit_state = GraphEditState::IDLE;
  update_submaps();
  Callbacks::on_candidate_graph_updated(edit);
  Callbacks::on_graph_edit_state_changed(edit_state, pruned_mask);
  Callbacks::on_smoother_update_result(*isam2, trial.update_result);
  Callbacks::on_update_submaps(submaps);
  logger->info("candidate graph committed, pruned {} submap(s)", count_submaps(edit.applied_prune_ranges));
}

bool GlobalMapping::try_commit_candidate() {
  if (!candidate->connectivity.all_poses_reachable()) {
    notify_candidate_graph();
    logger->warn("candidate graph is disconnected: {}", candidate->diagnostic);
    return false;
  }

  try {
    commit_candidate(*candidate);
    candidate.reset();
    return true;
  } catch (const gtsam::IndeterminantLinearSystemException& e) {
    const auto nearby = gtsam::DefaultKeyFormatter(e.nearbyVariable());
    candidate->diagnostic = "Candidate graph is connected but still underconstrained near " + nearby + ". Add additional loop closures or find overlapping submaps.";
    notify_candidate_graph();
    logger->error("candidate graph failed trial iSAM2 build: {}", e.what());
    return false;
  } catch (const std::exception& e) {
    candidate->diagnostic = e.what();
    notify_candidate_graph();
    logger->error("candidate graph failed trial iSAM2 build: {}", e.what());
    return false;
  }
}

std::shared_ptr<gtsam::NonlinearFactorGraph> GlobalMapping::create_between_factors(int current) const {
  auto factors = std::make_shared<gtsam::NonlinearFactorGraph>();
  if (current == 0 || !params.enable_between_factors) {
    return factors;
  }

  const int last = current - 1;
  const gtsam::Pose3 init_delta = gtsam::Pose3((submaps[last]->T_world_origin.inverse() * submaps[current]->T_world_origin).matrix());

  if (params.between_registration_type == "NONE") {
    factors->add(gtsam::make_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(last), X(current), init_delta, gtsam::noiseModel::Isotropic::Precision(6, 1e6)));
    return factors;
  }

  gtsam::Values values;
  values.insert(X(0), gtsam::Pose3::Identity());
  values.insert(X(1), init_delta);

  gtsam::NonlinearFactorGraph graph;
  graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(X(0), gtsam::Pose3::Identity(), gtsam::noiseModel::Isotropic::Precision(6, 1e6));

  auto factor = gtsam::make_shared<gtsam_points::IntegratedGICPFactor>(X(0), X(1), submaps[last]->frame, submaps[current]->frame);
  factor->set_max_correspondence_distance(0.5);
  factor->set_num_threads(2);
  graph.add(factor);

  logger->debug("--- LM optimization ---");
  gtsam_points::LevenbergMarquardtExtParams lm_params;
  lm_params.setlambdaInitial(1e-12);
  lm_params.setMaxIterations(10);
  lm_params.callback = [this](const auto& status, const auto& values) { logger->debug(status.to_string()); };

#ifdef GTSAM_USE_TBB
  auto arena = static_cast<tbb::task_arena*>(tbb_task_arena.get());
  arena->execute([&] {
#endif
    gtsam_points::LevenbergMarquardtOptimizerExt optimizer(graph, values, lm_params);
    values = optimizer.optimize();

#ifdef GTSAM_USE_TBB
  });
#endif

  const gtsam::Pose3 estimated_delta = values.at<gtsam::Pose3>(X(1));
  const auto linearized = factor->linearize(values);
  const gtsam::Matrix6 H = linearized->hessianBlockDiagonal()[X(1)] + 1e6 * gtsam::Matrix6::Identity();

  factors->add(gtsam::make_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(last), X(current), estimated_delta, gtsam::noiseModel::Gaussian::Information(H)));
  return factors;
}

std::shared_ptr<gtsam::NonlinearFactorGraph> GlobalMapping::create_matching_cost_factors(int current) const {
  auto factors = std::make_shared<gtsam::NonlinearFactorGraph>();
  if (current == 0) {
    return factors;
  }

  const auto& current_submap = submaps.back();

  double previous_overlap = 0.0;
  double squared_max_implicit_loop_distance = params.max_implicit_loop_distance * params.max_implicit_loop_distance;

  for (int i = 0; i < current; i++) {
    if (is_pruned(i)) {
      continue;
    }
    const double squared_dist = (submaps[i]->T_world_origin.translation() - current_submap->T_world_origin.translation()).squaredNorm();
    if (squared_dist > squared_max_implicit_loop_distance) {
      continue;
    }

    const Eigen::Isometry3d delta = submaps[i]->T_world_origin.inverse() * current_submap->T_world_origin;
    const double overlap = gtsam_points::overlap_auto(submaps[i]->voxelmaps.back(), current_submap->frame, delta);

    previous_overlap = i == current - 1 ? overlap : previous_overlap;
    if (overlap < params.min_implicit_loop_overlap) {
      continue;
    }

    if (params.registration_error_factor_type == "VGICP") {
      for (const auto& voxelmap : submaps[i]->voxelmaps) {
        factors->emplace_shared<gtsam_points::IntegratedVGICPFactor>(X(i), X(current), voxelmap, subsampled_submaps[current]);
      }
    }
#ifdef GTSAM_POINTS_USE_CUDA
    else if (params.registration_error_factor_type == "VGICP_GPU") {
      append_gpu_matching_costs(*factors, i, current);
    }
#endif
    else {
      logger->warn("unknown registration error type ({})", params.registration_error_factor_type);
    }
  }

  if (previous_overlap < std::max(0.25, params.min_implicit_loop_overlap)) {
    logger->warn("previous submap has only a small overlap with the current submap ({})", previous_overlap);
    logger->warn("create a between factor to prevent the submap from being isolated");
    const int last = current - 1;
    const gtsam::Pose3 init_delta = gtsam::Pose3((submaps[last]->T_world_origin.inverse() * submaps[current]->T_world_origin).matrix());
    factors->add(gtsam::make_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(last), X(current), init_delta, gtsam::noiseModel::Isotropic::Precision(6, 1e6)));
  }

  return factors;
}

void GlobalMapping::update_submaps() {
  for (int i = 0; i < submaps.size(); i++) {
    if (is_pruned(i) || !isam2->valueExists(X(i))) {
      continue;
    }
    submaps[i]->T_world_origin = Eigen::Isometry3d(isam2->calculateEstimate<gtsam::Pose3>(X(i)).matrix());
  }
}

void GlobalMapping::rebuild_pruned_mask() {
  const auto ranges = union_submap_ranges(pruned_ranges, pending_source_pruned_ranges);
  pruned_mask = submap_ranges_to_mask(ranges, submaps.size());
}

bool GlobalMapping::is_pruned(const int submap_id) const {
  return is_submap_pruned(pruned_mask, submap_id);
}

int GlobalMapping::count_active_frames() const {
  int count = 0;
  for (int i = 0; i < submaps.size(); i++) {
    if (!is_pruned(i)) {
      count += submaps[i]->frames.size();
    }
  }
  return count;
}

gtsam::ISAM2Params GlobalMapping::create_isam2_params() const {
  gtsam::ISAM2Params isam2_params;
  if (params.use_isam2_dogleg) {
    gtsam::ISAM2DoglegParams dogleg_params;
    isam2_params.setOptimizationParams(dogleg_params);
  }
  isam2_params.relinearizeSkip = params.offline ? 1 : params.isam2_relinearize_skip;
  isam2_params.setRelinearizeThreshold(params.offline ? offline_relinearize_threshold : params.isam2_relinearize_thresh);
  return isam2_params;
}

gtsam_points::ISAM2ResultExt GlobalMapping::update_isam2(
  const gtsam::NonlinearFactorGraph& new_factors,
  const gtsam::Values& new_values,
  const gtsam::FactorIndices& remove_factors,
  bool full,
  OptimizationState* loop) {
  // An internal retry belongs to the original step. Keep its baseline and
  // avoid extra estimate snapshots in online or optimization-disabled maps.
  const bool measure = params.offline && params.enable_optimization && (loop || logger->should_log(spdlog::level::info));
  gtsam::Values before;
  if (measure) {
    if (!isam2->getLinearizationPoint().empty()) {
      before = isam2->calculateEstimate();
    }
    // On load or insertion, new poses have no previous optimizer estimate.
    before.insert_or_assign(new_values);
  }

  auto result = update_isam2_impl(new_factors, new_values, remove_factors, full);
  if (measure && result.num_values > 0) {
    const auto change = log_pose_change(*logger, full, before, isam2->calculateEstimate());
    if (loop) {
      *loop = advance_optimization(*loop, change);
    }
  }
  return result;
}

gtsam_points::ISAM2ResultExt GlobalMapping::update_isam2_impl(
  const gtsam::NonlinearFactorGraph& new_factors,
  const gtsam::Values& new_values,
  const gtsam::FactorIndices& remove_factors,
  bool full) {
  gtsam_points::ISAM2ResultExt result;

  gtsam::Key indeterminant_nearby_key = 0;
  try {
#ifdef GTSAM_USE_TBB
    auto arena = static_cast<tbb::task_arena*>(tbb_task_arena.get());
    arena->execute([&] {
#endif
      if (full && params.enable_optimization) {
        // The dummy optimizer only implements the factor-indices overload.
        auto update = full_update_params();
        update.removeFactorIndices = remove_factors;
        result = isam2->update(new_factors, new_values, update);
      } else {
        result = isam2->update(new_factors, new_values, remove_factors);
      }
#ifdef GTSAM_USE_TBB
    });
#endif
  } catch (const gtsam::IndeterminantLinearSystemException& e) {
    logger->error("an indeterminant linear system exception was caught during global map optimization!!");
    logger->error(e.what());
    indeterminant_nearby_key = e.nearbyVariable();
  } catch (const std::exception& e) {
    logger->error("an exception was caught during global map optimization!!");
    logger->error(e.what());
  }

  if (indeterminant_nearby_key != 0) {
    const gtsam::Symbol symbol(indeterminant_nearby_key);
    if (symbol.chr() == 'v' || symbol.chr() == 'b' || symbol.chr() == 'e') {
      indeterminant_nearby_key = X(symbol.index() / 2);
    }
    logger->warn("insert a damping factor at {} to prevent corruption", std::string(gtsam::Symbol(indeterminant_nearby_key)));

    gtsam::Values values = isam2->getLinearizationPoint();
    // Removed factors leave empty slots that must not enter a fresh optimizer.
    auto factors = filter_factors_by_keys(isam2->getFactorsUnsafe(), {});
    factors.emplace_shared<gtsam_points::LinearDampingFactor>(indeterminant_nearby_key, 6, 1e3);

    const auto isam2_params = create_isam2_params();

    if (params.enable_optimization) {
      isam2 = make_global_optimizer(isam2_params, params.offline);
    } else {
      isam2.reset(new gtsam_points::ISAM2ExtDummy(isam2_params));
    }

    logger->warn("reset isam2");
    return update_isam2_impl(factors, values, {}, false);
  }

  return result;
}

bool GlobalMapping::can_save() const {
  if (edit_state != GraphEditState::IDLE) {
    logger->error("cannot save while graph editing is in progress");
    return false;
  }
  const auto& graph = isam2->getFactorsUnsafe();
  if (std::any_of(graph.begin(), graph.end(), is_temporary_merge)) {
    logger->error("Cannot save with temporary merge constraints. Run Find overlapping submaps to complete the merge.");
    return false;
  }
  return true;
}

bool GlobalMapping::save(const std::string& path) {
  if (!can_save()) return false;
  optimize();
  return save_snapshot(path);
}

bool GlobalMapping::save_snapshot(const std::string& path) {
  if (!can_save()) return false;

  boost::filesystem::create_directories(path);

  const auto pruned_keys = collect_submap_state_keys(submap_ranges_to_ids(pruned_ranges));
  const auto active_factors = filter_factors_by_keys(isam2->getFactorsUnsafe(), pruned_keys);
  const auto active_values = filter_values_by_keys(isam2->calculateEstimate(), pruned_keys);
  const bool external_artifact_writer = static_cast<bool>(Callbacks::save_map_artifacts);
  gtsam::NonlinearFactorGraph serializable_factors;
  std::ostringstream graph_text;
  try {
    validate_factor_keys(active_factors, active_values);
    select_pose_gauge_anchor_key(find_pose_gauge_anchors(active_factors));
    for (int i = 0; i < submaps.size(); i++) {
      if (!is_pruned(i) && !active_values.exists(X(i))) {
        throw std::runtime_error("active submap pose is missing: X" + std::to_string(i));
      }
    }
    GraphMetadata metadata;
    metadata.num_submaps = submaps.size();
    metadata.num_all_frames = std::accumulate(submaps.begin(), submaps.end(), 0, [](int sum, const SubMap::ConstPtr& submap) { return sum + submap->frames.size(); });
    metadata.num_active_frames = count_active_frames();
    metadata.pruned_ranges = pruned_ranges;
    metadata.registration_sessions = registration_sessions;
    collect_matching_costs(active_factors, submaps, serializable_factors, metadata);
    write_graph_metadata(graph_text, metadata);
  } catch (const std::exception& e) {
    logger->error("cannot save inconsistent graph: {}", e.what());
    return false;
  }

  if (external_artifact_writer) {
    bool saved = false;
    Callbacks::save_map_artifacts(path, *export_submaps(), saved);
    if (!saved) {
      logger->error("cannot save map artifacts to {}", path);
      return false;
    }
  }

  logger->info("serializing factor graph to {}/graph.bin", path);
  serializeToBinaryFile(serializable_factors, path + "/graph.bin");
  serializeToBinaryFile(active_values, path + "/values.bin");

  std::ofstream ofs(path + "/graph.txt");
  ofs << graph_text.str();
  close_checked(ofs, path + "/graph.txt");

  std::ofstream odom_lidar_ofs(path + "/odom_lidar.txt");
  std::ofstream odom_imu_ofs(path + "/odom_imu.txt");
  std::ofstream traj_lidar_ofs, traj_imu_ofs;
  if (!external_artifact_writer) {
    traj_lidar_ofs.open(path + "/traj_lidar.txt");
    traj_imu_ofs.open(path + "/traj_imu.txt");
  }

  for (int i = 0; i < submaps.size(); i++) {
    if (!is_pruned(i)) {
      for (const auto& frame : submaps[i]->odom_frames) {
        write_tum_pose(odom_lidar_ofs, frame->stamp, frame->T_world_lidar);
        write_tum_pose(odom_imu_ofs, frame->stamp, frame->T_world_imu);
      }
      if (!external_artifact_writer) {
        write_submap_trajectories(traj_imu_ofs, traj_lidar_ofs, *submaps[i], submaps[i]->T_world_origin);
      }
    }

    // Keep every archived submap directory so IDs remain stable across reloads.
    submaps[i]->save((boost::format("%s/%06d") % path % i).str());
  }

  close_checked(odom_lidar_ofs, path + "/odom_lidar.txt");
  close_checked(odom_imu_ofs, path + "/odom_imu.txt");
  if (!external_artifact_writer) {
    close_checked(traj_lidar_ofs, path + "/traj_lidar.txt");
    close_checked(traj_imu_ofs, path + "/traj_imu.txt");
  }
  logger->info("saving config");
  GlobalConfig::instance()->dump(path + "/config");
  return true;
}

std::optional<std::vector<ExportSubMap>> GlobalMapping::export_submaps() const {
  if (edit_state != GraphEditState::IDLE) {
    logger->error("cannot export while graph editing is in progress");
    return std::nullopt;
  }

  std::vector<ExportSubMap> result;
  result.reserve(submaps.size());
  for (int i = 0; i < submaps.size(); i++) {
    if (!is_pruned(i) && submaps[i]) {
      result.push_back({submaps[i], submaps[i]->T_world_origin});
    }
  }
  return result;
}

gtsam_points::PointCloud::Ptr GlobalMapping::export_points() {
  const auto snapshot = export_submaps();
  return snapshot ? collect_export_points(*snapshot) : nullptr;
}

bool GlobalMapping::load(const std::string& path) {
  if (edit_state != GraphEditState::IDLE) {
    logger->error("cannot load another map while graph editing is in progress");
    return false;
  }

  std::ifstream ifs(path + "/graph.txt");
  if (!ifs) {
    logger->error("failed to open {}/graph.txt", path);
    return false;
  }

  GraphMetadata metadata;
  try {
    metadata = parse_graph_metadata(ifs);
    if (metadata.registration_sessions.empty() && metadata.num_submaps > 0) {
      metadata.registration_sessions.push_back({{0, metadata.num_submaps - 1}, legacy_registration_params(path, params)});
    }
  } catch (const std::exception& e) {
    logger->error("failed to parse {}/graph.txt: {}", path, e.what());
    return false;
  }

  // A failed read can leave a valid-looking prefix of the graph. Read both
  // archives before adding any submaps to the current session.
  const auto read_archive = [&](const std::string& file, auto& data) {
    try {
      if (gtsam::deserializeFromBinaryFile(file, data)) return true;
      logger->error("Failed to open {}", file);
    } catch (const std::exception& e) {
      logger->error("Failed to deserialize {}: {}", file, e.what());
    }
    return false;
  };
  gtsam::NonlinearFactorGraph loaded_graph;
  gtsam::Values loaded_values;
  if (!read_archive(path + "/graph.bin", loaded_graph) || !read_archive(path + "/values.bin", loaded_values)) {
    return false;
  }

  const int start_from_frame_id = submaps.size();
  const int num_submaps = metadata.num_submaps;
  const auto& matching_cost_factors = metadata.matching_cost_factors;
  const auto local_pruned_mask = submap_ranges_to_mask(metadata.pruned_ranges, num_submaps);
  const auto loaded_pruned_ranges = offset_submap_ranges(metadata.pruned_ranges, start_from_frame_id);

  logger->info("Load submaps (session_id={})", session_id);
  submaps.reserve(submaps.size() + num_submaps);
  subsampled_submaps.reserve(submaps.size() + num_submaps);
  for (int i = 0; i < num_submaps; i++) {
    auto submap = SubMap::load((boost::format("%s/%06d") % path % i).str());
    if (!submap) {
      return false;
    }
    submap->id += start_from_frame_id;
    submap->session_id = session_id;

    const auto& session = registration_session_for(metadata.registration_sessions, i);
    if (i == session.range.first) {
      // Sampling starts from the same seed regardless of merge order. Even
      // pruned submaps are visited to preserve sampling of later frames.
      mt.seed();
    }
    prepare_submap(submap, session.params);
    Callbacks::on_insert_submap(submap);
  }

  const int loaded_all_frames =
    std::accumulate(submaps.begin() + start_from_frame_id, submaps.end(), 0, [](int sum, const SubMap::ConstPtr& submap) { return sum + submap->frames.size(); });
  int loaded_active_frames = 0;
  for (int i = 0; i < num_submaps; i++) {
    if (!local_pruned_mask[i]) {
      loaded_active_frames += submaps[start_from_frame_id + i]->frames.size();
    }
  }
  if (loaded_all_frames != metadata.num_all_frames || loaded_active_frames != metadata.num_active_frames) {
    logger->error(
      "graph metadata frame counts do not match archived submaps (all: {} != {}, active: {} != {})",
      metadata.num_all_frames,
      loaded_all_frames,
      metadata.num_active_frames,
      loaded_active_frames);
    return false;
  }

  for (auto session : metadata.registration_sessions) {
    session.range.first += start_from_frame_id;
    session.range.last += start_from_frame_id;
    registration_sessions.push_back(session);
  }

  if (start_from_frame_id == 0) {
    pruned_ranges = loaded_pruned_ranges;
    pending_source_pruned_ranges.clear();
  } else {
    pending_source_pruned_ranges = loaded_pruned_ranges;
  }
  rebuild_pruned_mask();

  gtsam::Values values;
  gtsam::NonlinearFactorGraph graph;

  // remap keys in graph and values if dump previously loaded
  if (start_from_frame_id > 0) {
    std::map<gtsam::Key, gtsam::Key> rekey_mapping;
    for (int i = 0; i < num_submaps; i++) {
      rekey_mapping[X(i)] = X(i + start_from_frame_id);
      rekey_mapping[E(i * 2)] = E((i + start_from_frame_id) * 2);
      rekey_mapping[E(i * 2 + 1)] = E((i + start_from_frame_id) * 2 + 1);
      rekey_mapping[B(i * 2)] = B((i + start_from_frame_id) * 2);
      rekey_mapping[B(i * 2 + 1)] = B((i + start_from_frame_id) * 2 + 1);
      rekey_mapping[V(i * 2)] = V((i + start_from_frame_id) * 2);
      rekey_mapping[V(i * 2 + 1)] = V((i + start_from_frame_id) * 2 + 1);
    }

    logger->info("removing translation prior factors");
    auto remove_loc = std::remove_if(loaded_graph.begin(), loaded_graph.end(), [](const auto& factor) {
      return dynamic_cast<gtsam::PoseTranslationPrior<gtsam::Pose3>*>(factor.get()) != nullptr;
    });
    logger->info("removed {} prior factors", std::distance(remove_loc, loaded_graph.end()));
    loaded_graph.erase(remove_loc, loaded_graph.end());

    logger->info("removing damping factors");
    remove_loc =
      std::remove_if(loaded_graph.begin(), loaded_graph.end(), [](const auto& factor) { return dynamic_cast<gtsam_points::LinearDampingFactor*>(factor.get()) != nullptr; });
    logger->info("removed {} prior factors", std::distance(remove_loc, loaded_graph.end()));
    loaded_graph.erase(remove_loc, loaded_graph.end());

    logger->info("removing source pose anchors");
    remove_loc = std::remove_if(loaded_graph.begin(), loaded_graph.end(), [](const auto& factor) {
      return dynamic_cast<const gtsam::PriorFactor<gtsam::Pose3>*>(factor.get()) || dynamic_cast<const Pose3GaugeFactor*>(factor.get());
    });
    logger->info("removed {} prior factors", std::distance(remove_loc, loaded_graph.end()));
    loaded_graph.erase(remove_loc, loaded_graph.end());

    // rekey graph
    graph = loaded_graph;
    logger->info("rekeying factors");
    graph = graph.rekey(rekey_mapping);

    // rekey values
    for (auto it = loaded_values.begin(); it != loaded_values.end(); ++it) {
      auto matched_key = rekey_mapping.find(it->key);
      if (matched_key != rekey_mapping.end()) {
        values.insert(matched_key->second, it->value);
      } else {
        logger->warn("No remapping found for Value with key {}, keeping it as is", gtsam::Symbol(it->key).string());
        values.insert(it->key, it->value);
      }
    }
  } else {
    graph = loaded_graph;
    values = loaded_values;
  }

  const auto loaded_pruned_keys = collect_submap_state_keys(submap_ranges_to_ids(loaded_pruned_ranges));
  graph = filter_factors_by_keys(graph, loaded_pruned_keys);
  values = filter_values_by_keys(values, loaded_pruned_keys);

  logger->info("creating matching cost factors");
  append_matching_costs(graph, matching_cost_factors, start_from_frame_id);

  const size_t num_factors_before = graph.size();
  const auto remove_loc = std::remove_if(graph.begin(), graph.end(), [](const auto& factor) { return factor == nullptr; });
  graph.erase(remove_loc, graph.end());
  if (graph.size() != num_factors_before) {
    logger->warn("removed {} invalid factors", num_factors_before - graph.size());
    logger->warn("recovering factor graph");
    const auto recovered = recover_graph(graph, values, start_from_frame_id);
    logger->warn("add {} factors and {} values", recovered.first.size(), recovered.second.size());

    graph.add(recovered.first);
    values.insert_or_assign(recovered.second);
  }

  try {
    validate_factor_keys(graph, values);
    for (int i = 0; i < num_submaps; i++) {
      const int submap_id = start_from_frame_id + i;
      if (!local_pruned_mask[i] && !values.exists(X(submap_id))) {
        throw std::runtime_error("active submap pose is missing: X" + std::to_string(submap_id));
      }
    }
    if (start_from_frame_id == 0) {
      select_pose_gauge_anchor_key(find_pose_gauge_anchors(graph));
    }
  } catch (const std::exception& e) {
    logger->error("loaded graph is inconsistent: {}", e.what());
    return false;
  }

  if (start_from_frame_id <= 0) {
    Callbacks::on_smoother_update(*isam2, graph, values);
    auto result = update_isam2(graph, values);
    Callbacks::on_smoother_update_result(*isam2, result);

    update_submaps();
    committed_submap_count = submaps.size();
    Callbacks::on_update_submaps(submaps);
  } else {
    logger->info("skip optimization");
    this->new_factors->add(graph);
    this->new_values->insert(values);
    edit_state = GraphEditState::SESSION_MERGE_PENDING;
  }

  logger->info("done");
  session_id++;
  notify_graph_edit_state();

  return true;
}

void GlobalMapping::recover_graph() {
  if (edit_state != GraphEditState::IDLE) {
    logger->warn("cannot recover while graph editing is in progress");
    return;
  }

  const auto recovered = recover_graph(isam2->getFactorsUnsafe(), isam2->calculateEstimate(), 0);
  update_isam2(recovered.first, recovered.second);
  if (params.offline && (!recovered.first.empty() || !recovered.second.empty())) notify_graph_edit_state();
}

// Recover the graph by adding missing values and factors
std::pair<gtsam::NonlinearFactorGraph, gtsam::Values> GlobalMapping::recover_graph(const gtsam::NonlinearFactorGraph& graph, const gtsam::Values& values, int start_from_frame_id)
  const {
  logger->info("recovering graph");
  bool enable_imu = false;
  for (const auto& value : values) {
    const char chr = gtsam::Symbol(value.key).chr();
    enable_imu |= (chr == 'e' || chr == 'v' || chr == 'b');
  }
  for (const auto& factor : graph) {
    enable_imu |= dynamic_cast<gtsam::ImuFactor*>(factor.get()) != nullptr;
  }

  logger->info("enable_imu={}", enable_imu);

  logger->info("creating connectivity map");
  const bool pose_anchor_exists = !find_pose_gauge_anchors(graph).empty();
  std::unordered_map<gtsam::Key, std::set<gtsam::Key>> connectivity_map;
  for (const auto& factor : graph) {
    if (!factor) {
      continue;
    }

    for (const auto key : factor->keys()) {
      for (const auto key2 : factor->keys()) {
        connectivity_map[key].insert(key2);
      }
    }
  }

  logger->info("fixing missing values and factors");
  const auto prior_noise3 = gtsam::noiseModel::Isotropic::Precision(3, 1e6);
  const auto prior_noise6 = gtsam::noiseModel::Isotropic::Precision(6, 1e6);

  gtsam::NonlinearFactorGraph new_factors;
  gtsam::Values new_values;

  if (start_from_frame_id == 0 && !pose_anchor_exists) {
    const auto first_active = std::find_if(pruned_mask.begin(), pruned_mask.end(), [](const uint8_t value) { return value == 0; });
    if (first_active != pruned_mask.end()) {
      const int anchor_id = std::distance(pruned_mask.begin(), first_active);
      logger->warn("X{} prior is missing", anchor_id);
      new_factors.emplace_shared<gtsam_points::LinearDampingFactor>(X(anchor_id), 6, params.init_pose_damping_scale);
    }
  }

  for (int i = start_from_frame_id; i < submaps.size(); i++) {
    if (is_pruned(i)) {
      continue;
    }

    const auto& submap = submaps[i];
    const bool has_origin_pose = values.exists(X(i));
    const auto T_world_origin = has_origin_pose ? values.at<gtsam::Pose3>(X(i)) : gtsam::Pose3(submap->T_world_origin.matrix());
    if (!has_origin_pose) {
      logger->warn("X{} is missing", i);
      new_values.insert(X(i), T_world_origin);
    }

    const auto& recording = registration_session_for(registration_sessions, i).range;
    const bool has_active_next = i < recording.last && !is_pruned(i + 1);
    if (has_active_next && connectivity_map[X(i)].count(X(i + 1)) == 0) {
      logger->warn("X{} -> X{} is missing", i, i + 1);

      const Eigen::Isometry3d delta = submaps[i]->origin_odom_frame()->T_world_sensor().inverse() * submaps[i + 1]->origin_odom_frame()->T_world_sensor();
      new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(i), X(i + 1), gtsam::Pose3(delta.matrix()), prior_noise6);
    }

    if (!enable_imu) {
      continue;
    }

    const gtsam::imuBias::ConstantBias imu_biasL(submap->frames.front()->imu_bias);
    const gtsam::imuBias::ConstantBias imu_biasR(submap->frames.back()->imu_bias);
    const auto [v_origin_imuL, v_origin_imuR] = submap->endpoint_velocities_in_origin();

    const bool has_previous_in_session = i > recording.first;
    if (has_previous_in_session) {
      if (!values.exists(E(i * 2))) {
        logger->warn("E{} is missing", i * 2);
        new_values.insert(E(i * 2), T_world_origin * gtsam::Pose3(submap->T_origin_endpoint_L.matrix()));
      }
      if (!values.exists(V(i * 2))) {
        logger->warn("V{} is missing", i * 2);
        new_values.insert(V(i * 2), T_world_origin.rotation().rotate(v_origin_imuL));
      }
      if (!values.exists(B(i * 2))) {
        logger->warn("B{} is missing", i * 2);
        new_values.insert(B(i * 2), imu_biasL);
      }

      if (connectivity_map[X(i)].count(E(i * 2)) == 0) {
        logger->warn("X{} -> E{} is missing", i, i * 2);
        new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(i), E(i * 2), gtsam::Pose3(submap->T_origin_endpoint_L.matrix()), prior_noise6);
      }
      if (connectivity_map[X(i)].count(V(i * 2)) == 0) {
        logger->warn("X{} -> V{} is missing", i, i * 2);
        new_factors.emplace_shared<gtsam_points::RotateVector3Factor>(X(i), V(i * 2), v_origin_imuL, prior_noise3);
      }
      if (connectivity_map[B(i * 2)].count(B(i * 2)) == 0) {
        logger->warn("B{} -> B{} is missing", i * 2, i * 2);
        new_factors.emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(B(i * 2), imu_biasL, prior_noise6);
      }

      if (connectivity_map[B(i * 2)].count(B(i * 2 + 1)) == 0) {
        logger->warn("B{} -> B{} is missing", i * 2, i * 2 + 1);
        new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(B(i * 2), B(i * 2 + 1), gtsam::imuBias::ConstantBias(), prior_noise6);
      }
    }

    if (!values.exists(E(i * 2 + 1))) {
      logger->warn("E{} is missing", i * 2 + 1);
      new_values.insert(E(i * 2 + 1), T_world_origin * gtsam::Pose3(submap->T_origin_endpoint_R.matrix()));
    }
    if (!values.exists(V(i * 2 + 1))) {
      logger->warn("V{} is missing", i * 2 + 1);
      new_values.insert(V(i * 2 + 1), T_world_origin.rotation().rotate(v_origin_imuR));
    }
    if (!values.exists(B(i * 2 + 1))) {
      logger->warn("B{} is missing", i * 2 + 1);
      new_values.insert(B(i * 2 + 1), imu_biasR);
    }

    if (connectivity_map[X(i)].count(E(i * 2 + 1)) == 0) {
      logger->warn("X{} -> E{} is missing", i, i * 2 + 1);
      new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(i), E(i * 2 + 1), gtsam::Pose3(submap->T_origin_endpoint_R.matrix()), prior_noise6);
    }
    if (connectivity_map[X(i)].count(V(i * 2 + 1)) == 0) {
      logger->warn("X{} -> V{} is missing", i, i * 2 + 1);
      new_factors.emplace_shared<gtsam_points::RotateVector3Factor>(X(i), V(i * 2 + 1), v_origin_imuR, prior_noise3);
    }
    if (connectivity_map[B(i * 2 + 1)].count(B(i * 2 + 1)) == 0) {
      logger->warn("B{} -> B{} is missing", i * 2 + 1, i * 2 + 1);
      new_factors.emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(B(i * 2 + 1), imu_biasR, prior_noise6);
    }
  }

  logger->info("recovering done");

  return {new_factors, new_values};
}

}  // namespace glim
