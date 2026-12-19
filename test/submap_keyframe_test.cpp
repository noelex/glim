#include <gtest/gtest.h>

#include <filesystem>
#include <glim/mapping/callbacks.hpp>
#include <glim/mapping/sub_mapping.hpp>
#include <glim/util/config.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace glim {
namespace {
// Observe a fixed set of world points from different sensor poses so that
// translation and rotation can be varied independently of overlap.
EstimationFrame::Ptr scan(int id, double x, double yaw, double scene_y = 0.0, int count = 32) {
  auto frame = std::make_shared<EstimationFrame>();
  frame->id = id;
  frame->stamp = id * 0.1;
  frame->frame_id = FrameID::IMU;
  frame->T_lidar_imu.setIdentity();
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation().x() = x;
  pose.rotate(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
  frame->set_T_world_sensor(frame->frame_id, pose);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < count; ++i) {
    // Stay clear of voxel boundaries in both translated reference frames.
    points.push_back(pose.inverse() * Eigen::Vector3d(2.3 + i % 8, scene_y + 0.1 + i / 8, 0.1));
  }
  auto cloud = std::make_shared<gtsam_points::PointCloudCPU>(points);
  cloud->add_covs(std::vector<Eigen::Matrix4d>(points.size(), Eigen::Matrix4d::Identity()));
  frame->frame = cloud;
  return frame;
}

std::vector<int> select_keyframes(const std::string& strategy) {
  GlobalConfig::instance((std::filesystem::path(__FILE__).parent_path().parent_path() / "config").string());
  SubMappingParams params;
  params.enable_imu = params.enable_gpu = params.enable_gravity_estimation = false;
  params.create_between_factors = false;
  params.registration_error_factor_type = "VGICP";
  params.keyframe_update_strategy = strategy;
  params.keyframe_update_min_points = 16;
  params.keyframe_update_interval_trans = 0.8;
  params.keyframe_update_interval_rot = 0.5;
  params.max_keyframe_overlap = 0.6;
  params.keyframe_randomsampling_rate = 1.0;
  SubMapping mapping(params);
  std::vector<int> selected;
  auto& callback = SubMappingCallbacks::on_new_keyframe;
  const int slot = callback.add([&](int i, const EstimationFrame::ConstPtr&) { selected.push_back(i); });
  mapping.insert_frame(scan(0, 0.0, 0.0));
  mapping.insert_frame(scan(1, 0.6, 0.0));
  mapping.insert_frame(scan(2, 0.9, 0.0));  // Motion accumulates from frame 0.
  mapping.insert_frame(scan(3, 1.2, 0.0));
  mapping.insert_frame(scan(4, 1.2, 0.6));
  mapping.insert_frame(scan(5, 1.2, 0.6, 10.0));  // Same pose, new geometry.
  mapping.insert_frame(scan(6, 3.0, 0.6, 10.0, 16));  // Too sparse even with motion.
  mapping.insert_frame(scan(7, 3.0, 0.6));  // SubMapping buffers one input frame.
  callback.remove(slot);
  return selected;
}

TEST(SubmapKeyframes, AdaptiveTriggersOnMotionOrLowOverlap) {
  EXPECT_EQ(select_keyframes("ADAPTIVE"), (std::vector<int>{0, 2, 4, 5}));
}

TEST(SubmapKeyframes, SingleCriterionStrategiesRemainIndependent) {
  EXPECT_EQ(select_keyframes("OVERLAP"), (std::vector<int>{0, 5}));
  EXPECT_EQ(select_keyframes("DISPLACEMENT"), (std::vector<int>{0, 2, 4}));
}

TEST(SubmapKeyframes, RedeskewSelectsTheCloudWithoutDisablingImuSmoothing) {
  GlobalConfig::instance((std::filesystem::path(__FILE__).parent_path().parent_path() / "config").string());
  SubMappingParams params;
  params.enable_imu = true;
  params.enable_gpu = params.enable_gravity_estimation = false;
  params.registration_error_factor_type = "VGICP";
  params.keyframe_randomsampling_rate = 1.0;

  auto first = scan(0, 0.0, 0.0);
  first->v_world_imu.setZero();
  first->imu_bias.setZero();
  // Offset the raw scan so we can tell which cloud reached the keyframe.
  auto raw = std::make_shared<PreprocessedFrame>();
  raw->stamp = raw->scan_end_time = first->stamp;
  raw->k_neighbors = 3;
  for (int i = 0; i < first->frame->size(); ++i) {
    raw->points.push_back(first->frame->points[i] + Eigen::Vector4d(0.25, 0, 0, 0));
    raw->times.push_back(0.0);
    raw->neighbors.insert(raw->neighbors.end(), {0, 1, 8});
  }
  first->raw_frame = raw;

  for (const bool redeskew : {false, true}) {
    params.enable_keyframe_redeskew = redeskew;
    SubMapping mapping(params);
    mapping.insert_imu(0.05, Eigen::Vector3d(0, 0, 9.81), Eigen::Vector3d::Zero());
    EstimationFrame::ConstPtr keyframe;
    auto& callback = SubMappingCallbacks::on_new_keyframe;
    const int slot = callback.add([&](int, const EstimationFrame::ConstPtr& frame) { keyframe = frame; });
    mapping.insert_frame(first);
    mapping.insert_frame(scan(1, 0.0, 0.0));
    callback.remove(slot);
    ASSERT_TRUE(keyframe);
    EXPECT_GE(keyframe->imu_rate_trajectory.cols(), 2);
    ASSERT_EQ(keyframe->frame->size(), first->frame->size());
    EXPECT_TRUE(keyframe->frame->points[0].isApprox(redeskew ? raw->points[0] : first->frame->points[0]));
    if (!redeskew) EXPECT_TRUE(keyframe->frame->covs[0].isApprox(first->frame->covs[0]));
  }
}
}  // namespace
}  // namespace glim
