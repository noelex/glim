#include <glim/mapping/sub_mapping.hpp>
#include <glim/mapping/mapping_metrics.hpp>
#include <glim/odometry/submap_gravity_feedback.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <spdlog/spdlog.h>
#include <gtsam/geometry/Unit3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/nonlinear/LinearContainerFactor.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/Marginals.h>

#include <gtsam_points/config.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/types/point_cloud_gpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>
#include <gtsam_points/factors/integrated_gicp_factor.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#include <gtsam_points/factors/rotate_vector3_factor.hpp>
#include <gtsam_points/optimizers/levenberg_marquardt_ext.hpp>
#include <gtsam_points/cuda/cuda_stream.hpp>
#include <gtsam_points/cuda/stream_temp_buffer_roundrobin.hpp>

#include <glim/util/config.hpp>
#include <glim/util/convert_to_string.hpp>
#include <glim/common/imu_integration.hpp>
#include <glim/common/cloud_deskewing.hpp>
#include <glim/common/cloud_covariance_estimation.hpp>
#include <glim/mapping/callbacks.hpp>
#include <glim/mapping/pose3_gauge_factor.hpp>
#include "submap_convergence.hpp"

#ifdef GTSAM_USE_TBB
#include <tbb/task_arena.h>
#endif

namespace glim {

using gtsam::symbol_shorthand::B;
using gtsam::symbol_shorthand::V;
using gtsam::symbol_shorthand::X;

using Callbacks = SubMappingCallbacks;

namespace {
constexpr double degrees_to_radians = 0.017453292519943295;
constexpr double gravity_sigma_floor = 2.0 * degrees_to_radians;
constexpr double minimum_imu_duration = 1.0;  // Seconds covered by valid IMU factors.
constexpr double minimum_imu_coverage = 0.8;

SubMap::GravityObservation gravity_observation(const gtsam_points::LevenbergMarquardtOptimizerExt& optimizer, gtsam::Key center) {
  const auto& values = optimizer.values();
  gtsam::Matrix23 H_direction;
  const auto direction = values.at<gtsam::Pose3>(center).rotation().unrotate(gtsam::Unit3(0, 0, -1), H_direction);
  gtsam::Marginals marginals(*optimizer.linearize(), values);
  const gtsam::Matrix3 rotation_covariance = marginals.marginalCovariance(center).topLeftCorner<3, 3>();
  Eigen::Matrix2d covariance = H_direction * rotation_covariance * H_direction.transpose();
  covariance = (0.5 * (covariance + covariance.transpose())).eval();
  if (!covariance.allFinite() || covariance(0, 0) <= 0.0 || covariance.determinant() <= 0.0) {
    throw std::runtime_error("invalid gravity covariance");
  }
  covariance.diagonal().array() += gravity_sigma_floor * gravity_sigma_floor;
  return {direction.unitVector(), covariance};
}
}  // namespace

SubMappingParams::SubMappingParams() {
  Config config(GlobalConfig::get_config_path("config_sub_mapping"));

  enable_imu = config.param<bool>("sub_mapping", "enable_imu", true);
  enable_optimization = config.param<bool>("sub_mapping", "enable_optimization", true);
  enable_keyframe_redeskew = config.param<bool>("sub_mapping", "enable_keyframe_redeskew").value_or(true);
  enable_gravity_estimation = config.has_param("sub_mapping", "enable_gravity_estimation") && config.param<bool>("sub_mapping", "enable_gravity_estimation", false);
  imu_bias_noise_acc = 1e-4;
  imu_bias_noise_gyro = 1e-5;
  if (enable_gravity_estimation) {
    Config sensors(GlobalConfig::get_config_path("config_sensors"));
    if (sensors.has_param("sensors", "imu_bias_noise")) {
      imu_bias_noise_acc = imu_bias_noise_gyro = sensors.param<double>("sensors", "imu_bias_noise", 1e-4);
    }
    if (sensors.has_param("sensors", "imu_bias_noise_acc")) {
      imu_bias_noise_acc = sensors.param<double>("sensors", "imu_bias_noise_acc", imu_bias_noise_acc);
    }
    if (sensors.has_param("sensors", "imu_bias_noise_gyro")) {
      imu_bias_noise_gyro = sensors.param<double>("sensors", "imu_bias_noise_gyro", imu_bias_noise_gyro);
    }
  }

  max_num_keyframes = config.param<int>("sub_mapping", "max_num_keyframes", 15);

  keyframe_update_strategy = config.param<std::string>("sub_mapping", "keyframe_update_strategy", "OVERLAP");
  keyframe_update_min_points = config.param<int>("sub_mapping", "keyframe_update_min_points", 500);
  keyframe_update_interval_rot = config.param<double>("sub_mapping", "keyframe_update_interval_rot", 3.15);
  keyframe_update_interval_trans = config.param<double>("sub_mapping", "keyframe_update_interval_trans", 1.0);
  max_keyframe_overlap = config.param<double>("sub_mapping", "max_keyframe_overlap", 0.8);

  create_between_factors = config.param<bool>("sub_mapping", "create_between_factors", true);
  between_registration_type = config.param<std::string>("sub_mapping", "between_registration_type", "GICP");

  registration_error_factor_type = config.param<std::string>("sub_mapping", "registration_error_factor_type", "VGICP");
  keyframe_randomsampling_rate = config.param<double>("sub_mapping", "keyframe_randomsampling_rate", 0.1);
  keyframe_voxel_resolution = config.param<double>("sub_mapping", "keyframe_voxel_resolution", 0.5);
  keyframe_voxelmap_levels = config.param<int>("sub_mapping", "keyframe_voxelmap_levels", 3);
  keyframe_voxelmap_scaling_factor = config.param<double>("sub_mapping", "keyframe_voxelmap_scaling_factor", 2.0);

  submap_downsample_resolution = config.param<double>("sub_mapping", "submap_downsample_resolution", 0.25);
  submap_voxel_resolution = config.param<double>("sub_mapping", "submap_voxel_resolution", 0.5);
  submap_target_num_points = config.param<int>("sub_mapping", "submap_target_num_points", -1);

  enable_gpu = false;
  if (registration_error_factor_type.find("GPU") != std::string::npos) {
    enable_gpu = true;
  }
}

SubMappingParams::~SubMappingParams() {}

SubMapping::SubMapping(const SubMappingParams& params) : params(params) {
  if (params.enable_gravity_estimation && (!params.enable_imu || !params.enable_optimization)) {
    logger->warn("submap gravity estimation requires IMU factors and optimization");
    this->params.enable_gravity_estimation = false;
  }
  submap_count = 0;
  imu_integration.reset(new IMUIntegration);
  if (params.enable_imu && params.enable_keyframe_redeskew) {
    deskewing = std::make_unique<CloudDeskewing>();
    covariance_estimation = std::make_unique<CloudCovarianceEstimation>();
  }

  values.reset(new gtsam::Values);
  graph.reset(new gtsam::NonlinearFactorGraph);

#ifdef GTSAM_POINTS_USE_CUDA
  stream = std::make_shared<gtsam_points::CUDAStream>();
  stream_buffer_roundrobin = std::make_shared<gtsam_points::StreamTempBufferRoundRobin>(8);
#endif

#ifdef GTSAM_USE_TBB
  tbb_task_arena = std::make_shared<tbb::task_arena>(1);
#endif
}

SubMapping::~SubMapping() {}

void SubMapping::insert_imu(const double stamp, const Eigen::Vector3d& linear_acc, const Eigen::Vector3d& angular_vel) {
  Callbacks::on_insert_imu(stamp, linear_acc, angular_vel);
  if (params.enable_imu) {
    imu_integration->insert_imu(stamp, linear_acc, angular_vel);
  }
}

void SubMapping::insert_frame(const EstimationFrame::ConstPtr& odom_frame_) {
  logger->trace("insert_frame frame_id={} stamp={}", odom_frame_->id, odom_frame_->stamp);
  Callbacks::on_insert_frame(odom_frame_);

  delayed_input_queue.emplace_back(odom_frame_);
  if (delayed_input_queue.size() < 2) {
    return;
  }

  EstimationFrame::Ptr odom_frame = delayed_input_queue.front()->clone();
  delayed_input_queue.pop_front();
  EstimationFrame::ConstPtr next_frame = delayed_input_queue.front();

  if (params.enable_imu) {
    logger->debug("smoothing trajectory");
    // Smoothing IMU-based pose estimation
    gtsam::NavState nav_world_imu(gtsam::Pose3(odom_frame->T_world_imu.matrix()), odom_frame->v_world_imu);
    gtsam::imuBias::ConstantBias imu_bias(odom_frame->imu_bias);

    std::vector<double> imu_stamps;
    std::vector<Eigen::Isometry3d> imu_poses;
    // Keep the exported IMU trajectory in the original scan's gravity frame even if feedback has advanced.
    const auto* gravity = odom_frame->get_custom_data<Eigen::Vector3d>(SubmapGravityFeedback::deskew_gravity_key);
    imu_integration->integrate_imu(odom_frame->stamp, next_frame->stamp, nav_world_imu, imu_bias, imu_stamps, imu_poses, gravity);

    gtsam::Values values;
    for (int i = 0; i < imu_stamps.size(); i++) {
      values.insert(X(i), gtsam::Pose3(imu_poses[i].matrix()));
    }

    gtsam::NonlinearFactorGraph graph;
    graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(X(0), gtsam::Pose3(odom_frame->T_world_imu.matrix()), gtsam::noiseModel::Isotropic::Sigma(6, 1e-5));
    graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(X(imu_stamps.size() - 1), gtsam::Pose3(next_frame->T_world_imu.matrix()), gtsam::noiseModel::Isotropic::Sigma(6, 1e-5));
    for (int i = 1; i < imu_stamps.size(); i++) {
      const double dt = (imu_stamps[i] - imu_stamps[i - 1]) / (next_frame->stamp - odom_frame->stamp);
      const Eigen::Isometry3d T_last_current = imu_poses[i - 1].inverse() * imu_poses[i];
      graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(i - 1), X(i), gtsam::Pose3(T_last_current.matrix()), gtsam::noiseModel::Isotropic::Sigma(6, dt + 1e-2));
    }

    gtsam::LevenbergMarquardtParams lm_params;
    lm_params.setAbsoluteErrorTol(1e-6);
    lm_params.setRelativeErrorTol(1e-6);
    lm_params.setMaxIterations(5);

#ifdef GTSAM_USE_TBB
    auto arena = static_cast<tbb::task_arena*>(this->tbb_task_arena.get());
    arena->execute([&] {
#endif
      values = gtsam::LevenbergMarquardtOptimizer(graph, values, lm_params).optimize();
#ifdef GTSAM_USE_TBB
    });
#endif

    odom_frame->imu_rate_trajectory.resize(8, imu_stamps.size());
    for (int i = 0; i < imu_stamps.size(); i++) {
      const gtsam::Pose3 imu_pose = values.at<gtsam::Pose3>(X(i));
      const Eigen::Vector3d trans(imu_pose.translation());
      const Eigen::Quaterniond quat(imu_pose.rotation().toQuaternion());
      odom_frame->imu_rate_trajectory.col(i) << imu_stamps[i], trans, quat.x(), quat.y(), quat.z(), quat.w();
    }
  }

#ifdef GTSAM_POINTS_USE_CUDA
  if (params.enable_gpu && !odom_frame->frame->points_gpu) {
    if (params.enable_gpu) {
      auto stream = std::static_pointer_cast<gtsam_points::CUDAStream>(this->stream);
      auto frame_gpu = gtsam_points::PointCloudGPU::clone(*odom_frame->frame, *stream);
      odom_frame->frame = frame_gpu;
    }
  }
#endif

  const int current = odom_frames.size();
  const int last = current - 1;
  odom_frames.push_back(odom_frame);
  values->insert(X(current), gtsam::Pose3(odom_frame->T_world_sensor().matrix()));
  const bool estimate_gravity = params.enable_gravity_estimation && odom_frames.front()->frame_id == FrameID::IMU;

  if (params.enable_imu && odom_frame->frame_id != FrameID::IMU) {
    logger->warn("odom frames are not estimated in the IMU frame while sub_mapping requires IMU estimation");
  }

  // Fix the first frame
  if (current == 0) {
    logger->debug("first frame in submap");
    const auto& initial_pose = values->at<gtsam::Pose3>(X(0));
    if (estimate_gravity) {
      graph->emplace_shared<Pose3GaugeFactor>(X(0), initial_pose, gtsam::noiseModel::Isotropic::Precision(4, 1e8));
    } else {
      graph->emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(X(0), initial_pose, gtsam::noiseModel::Isotropic::Precision(6, 1e8));
    }
  }
  // Create a relative pose factor between consecutive frames
  else if (params.create_between_factors) {
    logger->debug("create between factors");
    const Eigen::Isometry3d delta = odom_frames[last]->T_world_sensor().inverse() * odom_frame->T_world_sensor();

    if (params.between_registration_type == "GICP") {
      const auto& last_frame = odom_frames[last]->frame;
      const auto& current_frame = odom_frames[current]->frame;

      gtsam::noiseModel::Base::shared_ptr noise_model;
      if (last_frame->size() < 500 || current_frame->size() < 500) {
        logger->warn("use an identity covariance because either of last or current frames have too few points (last={} current={})", last_frame->size(), current_frame->size());
        noise_model = gtsam::noiseModel::Isotropic::Precision(6, 1e3);
      } else {
        auto factor = gtsam::make_shared<gtsam_points::IntegratedGICPFactor>(X(last), X(current), last_frame, current_frame);
        auto linearized = factor->linearize(*values);
        // graph->emplace_shared<gtsam::LinearContainerFactor>(linearized, *values);

        gtsam::Matrix H = linearized->hessianBlockDiagonal()[X(current)];
        noise_model = gtsam::noiseModel::Gaussian::Information(H);
      }

      graph->emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(last), X(current), gtsam::Pose3(delta.matrix()), noise_model);
    } else if (params.between_registration_type == "NONE") {
      graph->emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(last), X(current), gtsam::Pose3(delta.matrix()), gtsam::noiseModel::Isotropic::Precision(6, 1e3));
    } else {
      logger->warn("unknown between registration type ({})", params.between_registration_type);
    }
  }

  // Create an IMU preintegration factor
  if (params.enable_imu) {
    logger->debug("create IMU factor");
    const gtsam::imuBias::ConstantBias imu_bias(odom_frame->imu_bias);

    values->insert(V(current), odom_frame->v_world_imu);
    values->insert(B(current), imu_bias);

    const auto velocity_noise = gtsam::noiseModel::Isotropic::Precision(3, 1e3);
    if (estimate_gravity) {
      const gtsam::Vector3 local_velocity = values->at<gtsam::Pose3>(X(current)).rotation().unrotate(odom_frame->v_world_imu);
      graph->emplace_shared<gtsam_points::RotateVector3Factor>(X(current), V(current), local_velocity, velocity_noise);
      if (current == 0) {
        gtsam::Vector6 prior_sigmas;
        prior_sigmas << gtsam::Vector3::Constant(0.1), gtsam::Vector3::Constant(0.01);
        graph->emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(B(0), imu_bias, gtsam::noiseModel::Diagonal::Sigmas(prior_sigmas));
      }
    } else {
      graph->emplace_shared<gtsam::PriorFactor<gtsam::Vector3>>(V(current), odom_frame->v_world_imu, velocity_noise);
      graph->emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(B(current), imu_bias, gtsam::noiseModel::Isotropic::Precision(6, 1e6));
    }

    if (current != 0) {
      const auto& integration_bias = estimate_gravity ? values->at<gtsam::imuBias::ConstantBias>(B(last)) : imu_bias;
      const int num_integrated = imu_integration->integrate_imu_for_factor(odom_frames[last]->stamp, odom_frame->stamp, integration_bias);

      const double dt = odom_frame->stamp - odom_frames[last]->stamp;
      gtsam::SharedNoiseModel bias_noise;
      if (estimate_gravity) {
        const double sqrt_dt = std::sqrt(std::max(dt, 0.01));
        gtsam::Vector6 bias_sigmas;
        bias_sigmas << gtsam::Vector3::Constant(params.imu_bias_noise_acc * sqrt_dt), gtsam::Vector3::Constant(params.imu_bias_noise_gyro * sqrt_dt);
        bias_noise = gtsam::noiseModel::Diagonal::Sigmas(bias_sigmas);
      } else {
        bias_noise = gtsam::noiseModel::Isotropic::Precision(6, 1e6);
      }
      graph->emplace_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(B(last), B(current), gtsam::imuBias::ConstantBias(), bias_noise);
      if (num_integrated >= 2) {
        graph->emplace_shared<gtsam::ImuFactor>(X(last), V(last), X(current), V(current), B(last), imu_integration->integrated_measurements());
        if (odom_frames[last]->frame_id == FrameID::IMU && odom_frame->frame_id == FrameID::IMU) {
          imu_covered_duration += dt;
        }
      } else {
        logger->warn("insufficient IMU data between LiDAR frames!! (sub_mapping)");
        graph->emplace_shared<gtsam::BetweenFactor<gtsam::Vector3>>(V(last), V(current), gtsam::Vector3::Zero(), gtsam::noiseModel::Isotropic::Precision(3, 1.0));
      }
    }
  }

  const size_t num_points = odom_frame->frame ? odom_frame->frame->size() : 0;
  bool insert_as_keyframe = false;
  if (keyframes.empty()) {
    insert_as_keyframe = num_points > 0;
  } else if (num_points > params.keyframe_update_min_points) {
    const auto& strategy = params.keyframe_update_strategy;
    const bool use_motion = strategy == "ADAPTIVE" || strategy == "DISPLACEMENT";
    const bool use_overlap = strategy == "ADAPTIVE" || strategy == "OVERLAP";
    if (!use_motion && !use_overlap) {
      logger->warn("unknown keyframe update strategy ({})", strategy);
    }

    const Eigen::Isometry3d delta = keyframes.back()->T_world_sensor().inverse() * odom_frame->T_world_sensor();
    // Long stretches of similar geometry can retain high overlap for several metres.
    // Test motion first so a forced keyframe needs no GPU overlap query.
    if (use_motion) {
      insert_as_keyframe = delta.translation().norm() > params.keyframe_update_interval_trans ||
                           Eigen::AngleAxisd(delta.linear()).angle() > params.keyframe_update_interval_rot;
    }
    if (use_overlap && !insert_as_keyframe) {
      if (keyframes.back()->voxelmaps.empty() || num_points < 10) {
        logger->warn("voxelmap or odom_frame is empty!! (voxelmap={} odom_frame={})", keyframes.back()->voxelmaps.size(), num_points);
      } else {
        const double overlap = gtsam_points::overlap_auto(keyframes.back()->voxelmaps.back(), odom_frame->frame, delta);
        insert_as_keyframe = overlap < params.max_keyframe_overlap;
      }
    }
  }

  // Create a new keyframe
  if (insert_as_keyframe) {
    logger->debug("insert frame as keyframe");
    insert_keyframe(current, odom_frame);
    Callbacks::on_new_keyframe(current, keyframes.back());

    // Create registration error factors (fully connected)
    for (int i = 0; i < keyframes.size() - 1; i++) {
      if (keyframes[i]->frame->size() == 0 || keyframes.back()->frame->size() == 0) {
        logger->warn(
          "skip creation of registration error factors because keyframe has no points (keyframe[i]={}, keyframe[-1]={})",
          keyframes[i]->frame->size(),
          keyframes.back()->frame->size());
      }

      if (params.registration_error_factor_type == "VGICP") {
        for (const auto& voxelmap : keyframes[i]->voxelmaps) {
          if (!voxelmap) {
            logger->warn("voxelmap is empty!");
            continue;
          }

          graph->emplace_shared<gtsam_points::IntegratedVGICPFactor>(X(keyframe_indices[i]), X(current), voxelmap, keyframes.back()->frame);
        }
      }
#ifdef GTSAM_POINTS_USE_CUDA
      else if (params.registration_error_factor_type == "VGICP_GPU") {
        auto roundrobin = std::static_pointer_cast<gtsam_points::StreamTempBufferRoundRobin>(stream_buffer_roundrobin);
        auto stream_buffer = roundrobin->get_stream_buffer();
        const auto& stream = stream_buffer.first;
        const auto& buffer = stream_buffer.second;

        for (const auto& voxelmap : keyframes[i]->voxelmaps) {
          if (!voxelmap) {
            logger->warn("voxelmap is empty!");
            continue;
          }

          auto factor = gtsam::make_shared<gtsam_points::IntegratedVGICPFactorGPU>(X(keyframe_indices[i]), X(current), voxelmap, keyframes.back()->frame, stream, buffer);
          if (estimate_gravity) {
            factor->enable_relative_linearization();
          }
          graph->add(factor);
        }
      }
#endif
      else {
        logger->warn("unknown registration error factor type ({})", params.registration_error_factor_type);
      }
    }
  }

  if (odom_frames.size() >= 2) {
    // Drop unnecessary points data
    // The last frame may be required to compute the relative pose factor
    auto& previous = odom_frames[odom_frames.size() - 2];
    auto compact = previous->clone_wo_points();
    // Keep just the gravity used for this scan until the center frame is known.
    const auto gravity = previous->custom_data.find(SubmapGravityFeedback::deskew_gravity_key);
    if (gravity != previous->custom_data.end()) compact->custom_data.insert(*gravity);
    previous = std::move(compact);
  }

  auto new_submap = create_submap();

  if (new_submap) {
    new_submap->id = submap_count++;
    if (auto* feedback = odom_frame->get_custom_data<SubmapGravityFeedback>(SubmapGravityFeedback::key)) {
      feedback->observe(*new_submap);
    }
    submap_queue.push_back(new_submap);
    Callbacks::on_new_submap(new_submap);

    odom_frames.clear();
    keyframes.clear();
    keyframe_indices.clear();
    values.reset(new gtsam::Values);
    graph.reset(new gtsam::NonlinearFactorGraph);
    imu_covered_duration = 0.0;
  }
}

void SubMapping::insert_keyframe(const int current, const EstimationFrame::ConstPtr& odom_frame) {
  gtsam_points::PointCloud::ConstPtr deskewed_frame = odom_frame->frame;
  // Reuse the odometry cloud and its covariances unless keyframe re-deskewing is enabled.
  if (deskewing && odom_frame->raw_frame && odom_frame->imu_rate_trajectory.cols() >= 2) {
    if (std::abs(odom_frame->stamp - odom_frame->imu_rate_trajectory(0, 0)) > 1e-3) {
      logger->warn("inconsistent frame stamp and imu_rate stamp!! (odom_frame={} imu_rate_trajectory={})", odom_frame->stamp, odom_frame->imu_rate_trajectory(0, 0));
    }
    if (odom_frame->raw_frame->scan_end_time > odom_frame->imu_rate_trajectory.rightCols<1>()[0] + 1e-3) {
      logger->warn(
        "imu_rate stamp does not cover the scan duration range!! (imu_rate_end={} scan_end={})",
        odom_frame->imu_rate_trajectory.rightCols<1>()[0],
        odom_frame->raw_frame->scan_end_time);
    }

    std::vector<double> imu_pred_times(odom_frame->imu_rate_trajectory.cols());
    std::vector<Eigen::Isometry3d> imu_pred_poses(odom_frame->imu_rate_trajectory.cols());
    for (int i = 0; i < odom_frame->imu_rate_trajectory.cols(); i++) {
      const Eigen::Matrix<double, 8, 1> imu = odom_frame->imu_rate_trajectory.col(i).transpose();
      imu_pred_times[i] = imu[0];
      imu_pred_poses[i].setIdentity();
      imu_pred_poses[i].translation() << imu[1], imu[2], imu[3];
      imu_pred_poses[i].linear() = Eigen::Quaterniond(imu[7], imu[4], imu[5], imu[6]).toRotationMatrix();
    }

    auto deskewed =
      deskewing
        ->deskew(odom_frame->T_lidar_imu.inverse(), imu_pred_times, imu_pred_poses, odom_frame->raw_frame->stamp, odom_frame->raw_frame->times, odom_frame->raw_frame->points);

    auto frame = std::make_shared<gtsam_points::PointCloudCPU>(deskewed);
    for (int i = 0; i < frame->size(); i++) {
      frame->points[i] = odom_frame->T_lidar_imu.inverse() * frame->points[i];
    }

    std::vector<Eigen::Vector4d> normals;
    std::vector<Eigen::Matrix4d> covs;
    covariance_estimation->estimate(frame->points_storage, odom_frame->raw_frame->neighbors, normals, covs);
    frame->add_normals(normals);
    frame->add_covs(covs);

    if (!odom_frame->raw_frame->intensities.empty()) {
      frame->add_intensities(odom_frame->raw_frame->intensities);
    }
    deskewed_frame = frame;
  }

  // Random sampling for registration error factors
  gtsam_points::PointCloud::Ptr subsampled_frame = gtsam_points::random_sampling(deskewed_frame, params.keyframe_randomsampling_rate, mt);

  EstimationFrame::Ptr keyframe(new EstimationFrame);
  *keyframe = *odom_frame;

  if (params.enable_gpu) {
#ifdef GTSAM_POINTS_USE_CUDA
    auto stream = std::static_pointer_cast<gtsam_points::CUDAStream>(this->stream);
    keyframe->frame = gtsam_points::PointCloudGPU::clone(*subsampled_frame, *stream);
    keyframe->voxelmaps.clear();

    for (int i = 0; i < params.keyframe_voxelmap_levels; i++) {
      const double resolution = params.keyframe_voxel_resolution * std::pow(params.keyframe_voxelmap_scaling_factor, i);
      auto voxelmap = std::make_shared<gtsam_points::GaussianVoxelMapGPU>(resolution, 8192 * 2, 10, 1e-3, *stream);
      voxelmap->insert(*keyframe->frame);
      keyframe->voxelmaps.push_back(voxelmap);
    }
#else
    logger->warn("GPU is enabled for sub_mapping but gtsam_points was built without CUDA!!");
#endif
  } else {
    keyframe->voxelmaps.clear();
    for (int i = 0; i < params.keyframe_voxelmap_levels; i++) {
      const double resolution = params.keyframe_voxel_resolution * std::pow(params.keyframe_voxelmap_scaling_factor, i);
      auto voxelmap = std::make_shared<gtsam_points::GaussianVoxelMapCPU>(resolution);
      voxelmap->insert(*keyframe->frame);
      keyframe->voxelmaps.push_back(voxelmap);
    }

    keyframe->frame = subsampled_frame;
  }

  keyframes.push_back(keyframe);
  keyframe_indices.push_back(current);
}

SubMap::Ptr SubMapping::create_submap(bool force_create) {
  logger->debug("|keyframes|={}", keyframes.size());
  if (keyframes.empty() || (!force_create && keyframes.size() < params.max_num_keyframes)) {
    return nullptr;
  }

  logger->debug("create_submap");
  using Clock = MappingMetrics::Clock;
  MappingMetrics::Local metrics;
  metrics.id = submap_count;
  metrics.gravity_enabled = params.enable_gravity_estimation;
  const auto solve_start = Clock::now();
  // Optimization
  Callbacks::on_optimize_submap(*graph, *values);
  gtsam_points::LevenbergMarquardtExtParams lm_params;
  lm_params.setMaxIterations(20);
  if (params.enable_gravity_estimation && odom_frames.front()->frame_id == FrameID::IMU && params.registration_error_factor_type == "VGICP_GPU") {
    lm_params.termination_criteria = SubmapConvergence(odom_frames.size());
  }
  if (Callbacks::on_optimization_status) {
    lm_params.callback = [](const gtsam_points::LevenbergMarquardtOptimizationStatus& status, const gtsam::Values& values) { Callbacks::on_optimization_status(status, values); };
  }
  gtsam_points::LevenbergMarquardtOptimizerExt optimizer(*graph, *values, lm_params);
  bool optimized_ok = false;
  if (params.enable_optimization) {
    try {
#ifdef GTSAM_USE_TBB
      auto arena = static_cast<tbb::task_arena*>(this->tbb_task_arena.get());
      arena->execute([&] {
#endif
        gtsam::Values optimized = optimizer.optimize();
        *values = optimized;
        optimized_ok = std::isfinite(optimizer.error());

#ifdef GTSAM_USE_TBB
      });
#endif
    } catch (std::exception& e) {
      logger->error("an exception was caught during sub map optimization");
      logger->error(e.what());
    }
  }

  metrics.solve_ms = MappingMetrics::ms(solve_start, Clock::now());
  // Create a submap by merging optimized frames
  SubMap::Ptr submap(new SubMap);
  submap->id = 0;

  const int center = odom_frames.size() / 2;
  if (params.enable_gravity_estimation) {
    const double duration = odom_frames.back()->stamp - odom_frames.front()->stamp;
    if (duration > 0.0) metrics.imu_coverage = imu_covered_duration / duration;
    if (const auto* down = odom_frames[center]->get_custom_data<Eigen::Vector3d>(SubmapGravityFeedback::deskew_gravity_key)) {
      if (down->allFinite() && down->norm() > 0.0) metrics.applied_down = down->normalized();
    }
    if (odom_frames.front()->frame_id != FrameID::IMU || odom_frames[center]->frame_id != FrameID::IMU) {
      logger->debug("gravity submap={} skipped: missing IMU poses", submap_count);
    } else if (!optimized_ok) {
      logger->debug("gravity submap={} skipped: optimization failed", submap_count);
    } else if (duration <= 0.0 || imu_covered_duration < minimum_imu_coverage * duration) {
      logger->debug("gravity submap={} skipped: IMU factor coverage={:.3f}/{:.3f} s", submap_count, imu_covered_duration, duration);
    } else if (imu_covered_duration < minimum_imu_duration) {
      logger->debug("gravity submap={} skipped: IMU factor duration={:.3f} s below {:.1f} s", submap_count, imu_covered_duration, minimum_imu_duration);
    } else {
      try {
        const auto covariance_start = std::chrono::steady_clock::now();
        submap->gravity = gravity_observation(optimizer, X(center));
        metrics.covariance_ms = MappingMetrics::ms(covariance_start, Clock::now());
        metrics.estimated_down = odom_frames[center]->T_world_imu.linear() * submap->gravity->direction;
        const auto& down = *metrics.estimated_down;
        const double tilt = std::atan2(down.head<2>().norm(), -down.z()) / degrees_to_radians;
        logger->debug("gravity submap={} tilt_change_deg={:.3f} imu_coverage={:.3f} solve_ms={:.1f} covariance_ms={:.1f}",
          submap_count, tilt, *metrics.imu_coverage, metrics.solve_ms, *metrics.covariance_ms);
      } catch (const std::exception& e) {
        logger->debug("gravity submap={} skipped: {}", submap_count, e.what());
      }
    }
    if (submap->gravity) {
      if (missing_gravity >= 3) logger->info("Submap gravity recovered at submap {}", submap_count);
      missing_gravity = 0;
    } else if (!force_create && ++missing_gravity == 3) {
      logger->warn("No gravity estimate for 3 consecutive complete submaps, last submap {}", submap_count);
    }
    metrics.missing_gravity = missing_gravity;
  }
  submap->T_world_origin = Eigen::Isometry3d(values->at<gtsam::Pose3>(X(center)).matrix());
  submap->T_origin_endpoint_L = submap->T_world_origin.inverse() * Eigen::Isometry3d(values->at<gtsam::Pose3>(X(0)).matrix());
  submap->T_origin_endpoint_R = submap->T_world_origin.inverse() * Eigen::Isometry3d(values->at<gtsam::Pose3>(X(odom_frames.size() - 1)).matrix());

  submap->odom_frames = odom_frames;
  submap->frames.resize(odom_frames.size());
  for (int i = 0; i < odom_frames.size(); i++) {
    EstimationFrame::Ptr frame(new EstimationFrame);
    *frame = *odom_frames[i];

    const Eigen::Isometry3d T_world_sensor(values->at<gtsam::Pose3>(X(i)).matrix());
    frame->set_T_world_sensor(odom_frames[i]->frame_id, T_world_sensor);

    if (params.enable_imu) {
      frame->v_world_imu = values->at<gtsam::Vector3>(V(i));
      frame->imu_bias = values->at<gtsam::imuBias::ConstantBias>(B(i)).vector();
    }

    submap->frames[i] = frame;
  }
  submap->local_endpoint_velocities = submap->endpoint_velocities_in_origin();

  const auto merge_start = Clock::now();
  logger->debug("merge frames");
  std::vector<gtsam_points::PointCloud::ConstPtr> keyframes_to_merge(keyframes.size());
  std::vector<Eigen::Isometry3d> poses_to_merge(keyframes.size());
  for (int i = 0; i < keyframes.size(); i++) {
    keyframes_to_merge[i] = keyframes[i]->frame;
    poses_to_merge[i] = submap->T_world_origin.inverse() * Eigen::Isometry3d(values->at<gtsam::Pose3>(X(keyframe_indices[i])).matrix());
  }

  // TODO: improve merging process
#ifdef GTSAM_POINTS_USE_CUDA
  if (params.enable_gpu) {
    // submap->frame = gtsam_points::merge_frames_gpu(poses_to_merge, keyframes_to_merge, submap_downsample_resolution);
  }
#endif

  if (submap->frame == nullptr) {
    submap->frame = gtsam_points::merge_frames(poses_to_merge, keyframes_to_merge, params.submap_downsample_resolution, params.submap_target_num_points);
  }
  logger->debug("|merged_submap|={}", submap->frame->size());
  metrics.created = Clock::now();
  metrics.merge_ms = MappingMetrics::ms(merge_start, metrics.created);
  metrics.local_ms = MappingMetrics::ms(solve_start, metrics.created);
  MappingMetrics::on_local(metrics);

  return submap;
}

std::vector<SubMap::Ptr> SubMapping::get_submaps() {
  std::vector<SubMap::Ptr> submaps;
  submap_queue.swap(submaps);
  return submaps;
}

std::vector<SubMap::Ptr> SubMapping::submit_end_of_sequence() {
  std::vector<SubMap::Ptr> submaps;
  if (!odom_frames.empty()) {
    auto new_submap = create_submap(true);

    if (new_submap) {
      new_submap->id = submap_count++;
      submaps.push_back(new_submap);
    }
  }

  return submaps;
}

}  // namespace glim
