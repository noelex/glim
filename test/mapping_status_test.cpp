#include <gtest/gtest.h>
#include <glim/mapping/sub_map.hpp>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include "mapping_status.hpp"

namespace glim {
namespace {
using namespace std::chrono_literals;
using Time = MappingMetrics::Clock::time_point;

TEST(DegeneracyOverlay, RestoresWeakAxisInTheScanGravityPlane) {
  const Eigen::Vector3d lidar(4, 2, 1);
  const Eigen::AngleAxisd tilt(0.4, Eigen::Vector3d::UnitX());
  const Eigen::Vector3d down = tilt * Eigen::Vector3d(0, 0, -9.81);
  const HorizontalConstraints axes{{12, 0.05}, {2, 0.5}, 1000, Eigen::Vector2d::UnitY()};
  const auto marker = DegeneracyOverlay::make(GeometryState::Single, lidar, down, axes);
  ASSERT_TRUE(marker);
  const auto& pose = marker->odom_from_marker;
  EXPECT_TRUE(pose.translation().isApprox(lidar));
  EXPECT_TRUE(pose.linear().col(2).isApprox(-down.normalized()));
  EXPECT_TRUE(pose.linear().col(0).isApprox(tilt * Eigen::Vector3d::UnitY()));
}

TEST(DegeneracyOverlay, OnlySingleRequiresADistinctMatchedDirection) {
  const Eigen::Vector3d lidar(4, 2, 1), down(0, 3, -9);
  HorizontalConstraints axes{{2, 0.5}, {2, 0.5}, 1000, Eigen::Vector2d::UnitX()};
  EXPECT_FALSE(DegeneracyOverlay::make(GeometryState::Single, lidar, down, axes));
  EXPECT_FALSE(DegeneracyOverlay::make(GeometryState::Single, lidar, down, std::nullopt));
  axes.strong.strength = 12;
  EXPECT_FALSE(DegeneracyOverlay::make(GeometryState::Normal, lidar, down, axes));
  EXPECT_FALSE(DegeneracyOverlay::make(GeometryState::Insufficient, lidar, down, axes));
  EXPECT_FALSE(DegeneracyOverlay::make(GeometryState::Dual, lidar, Eigen::Vector3d::Zero(), axes));
  const auto ring = DegeneracyOverlay::make(GeometryState::Dual, lidar, down, std::nullopt);
  ASSERT_TRUE(ring);
  EXPECT_TRUE(ring->odom_from_marker.translation().isApprox(lidar));
  EXPECT_TRUE(ring->odom_from_marker.linear().col(2).isApprox(-down.normalized()));
}

TEST(MappingHistory, IncludesInFlightSubmapUntilGlobalInsertionFinishes) {
  MappingHistory history;
  MappingMetrics::Local sample;
  for (int i = 0; i < 2; ++i) {
    sample.id = i;
    sample.created = Time{} + i * 1s;
    sample.local_ms = i + 10;
    history.generated(sample);
    history.submitted(i, sample.created + 100ms);
  }
  ASSERT_EQ(history.pending.size(), 2);
  EXPECT_DOUBLE_EQ(history.age(Time{} + 11s), 11);
  history.processed(0, Time{} + 2s, Time{} + 12s);
  EXPECT_EQ(history.pending.size(), 1);
  EXPECT_EQ(history.completed, 1);
  EXPECT_DOUBLE_EQ(history.age(Time{} + 12s), 11);
  const auto& item = history.stats.at(*history.last_completed);
  EXPECT_DOUBLE_EQ(item.local->local_ms, 10);
  EXPECT_EQ(item.wait_ms, 2000);
  EXPECT_EQ(item.global_ms, 10000);
  EXPECT_EQ(history.recent.back().id, 1);
  history.processed(1, Time{} + 12s, Time{} + 13s);
  EXPECT_DOUBLE_EQ(history.age(Time{} + 14s), 0);
  EXPECT_EQ(history.completed, 2);
}

TEST(MappingHistory, CustomBackendWithoutLocalTimingUsesSubmissionTime) {
  MappingHistory history;
  history.submitted(7, Time{});
  history.processed(7, Time{} + 10ms, Time{} + 40ms);
  EXPECT_EQ(history.stats.at(7).wait_ms, 10);
  EXPECT_EQ(history.stats.at(7).global_ms, 30);
  EXPECT_FALSE(history.stats.at(7).local);
  EXPECT_TRUE(history.pending.empty());
}

TEST(MappingHistory, TrendsKeepLastThirtyWithoutLosingDetails) {
  MappingHistory history;
  history.global_enabled = false;
  for (int id = 0; id < 42; ++id) {
    MappingMetrics::Local sample;
    sample.id = id;
    sample.local_ms = id;
    history.generated(sample);
  }
  EXPECT_TRUE(history.pending.empty());
  EXPECT_EQ(history.recent.size(), 30);
  EXPECT_EQ(history.recent.front().id, 12);
  EXPECT_EQ(history.local.samples.size(), 30);
  EXPECT_FLOAT_EQ(history.local.samples.back(), 41);
  EXPECT_EQ(history.stats.at(0).local->id, 0);
}

TEST(MappingHistory, GravityWaitsForMatchingMapEvenWhenBacklogExceedsHistory) {
  MappingHistory history;
  const Eigen::Vector3d down = -Eigen::Vector3d::UnitZ();
  MappingMetrics::Local sample;
  sample.id = 3;
  sample.imu_coverage = 0.9;
  history.generated(sample);
  history.update_map({3}, {{3, down}});
  sample.imu_coverage = 1.0;
  for (int id = 4; id < 40; ++id) {
    sample.id = id;
    history.generated(sample);
    ASSERT_EQ(history.gravity_samples().back().id, 3);
    EXPECT_EQ(history.gravity_samples().back().imu_coverage, 0.9);
    EXPECT_EQ(history.recent.back().id, id);
  }
  EXPECT_TRUE(history.map_down(3));
  EXPECT_FALSE(history.map_down(4));
  history.update_map({3, 4}, {{3, down}, {4, down}});
  EXPECT_EQ(history.gravity_samples().back().id, 4);
  EXPECT_EQ(history.gravity_samples().back().imu_coverage, 1.0);
  EXPECT_TRUE(history.map_down(4));
}

TEST(MappingHistory, MissingMapDataDoesNotReuseAnOlderDirection) {
  MappingHistory history;
  MappingMetrics::Local sample;
  sample.id = 0;
  history.generated(sample);
  sample.id = 1;
  history.generated(sample);
  history.update_map({0, 1}, {{0, -Eigen::Vector3d::UnitZ()}});
  EXPECT_EQ(history.gravity_samples().back().id, 1);
  EXPECT_FALSE(history.map_down(1));
  history.update_map({0, 1}, {});
  sample.id = 2;
  history.generated(sample);
  EXPECT_EQ(history.gravity_samples().back().id, 2);
  EXPECT_FALSE(history.map_down(0));
}

TEST(GravityOverlay, MapNeedsAnActiveVerticalPoseConstraint) {
  using gtsam::symbol_shorthand::X;
  gtsam::NonlinearFactorGraph graph;
  const auto noise = gtsam::noiseModel::Isotropic::Sigma(2, 0.001);
  const gtsam::Unit3 down(0, 0, -1);
  graph.emplace_shared<gtsam::Pose3AttitudeFactor>(X(0), gtsam::Unit3(1, 0, 0), noise, down);
  EXPECT_FALSE(MappingStatus::has_gravity_reference(graph));
  graph.emplace_shared<gtsam::Pose3AttitudeFactor>(X(1), down, noise, down);
  EXPECT_TRUE(MappingStatus::has_gravity_reference(graph));
  graph.remove(1);
  EXPECT_FALSE(MappingStatus::has_gravity_reference(graph));
}

TEST(GravityOverlay, ProjectsMapDownAtTheSameScanAfterReoptimization) {
  const auto rotation = [](double roll, double yaw) {
    return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
  };
  auto center = std::make_shared<EstimationFrame>();
  center->frame_id = FrameID::IMU;
  center->T_world_imu = Eigen::Isometry3d(rotation(0.4, 1.2));
  SubMap map;
  map.frames.resize(3);
  map.odom_frames = {nullptr, center, nullptr};
  map.T_world_origin = Eigen::Isometry3d(rotation(0.3, -0.7));
  const auto before = gravity::map_down_in_odometry(map);
  ASSERT_TRUE(before);
  EXPECT_TRUE(before->isApprox(rotation(0.1, 1.2) * -Eigen::Vector3d::UnitZ()));
  map.T_world_origin = Eigen::Isometry3d(rotation(0.4, -0.7));
  const auto after = gravity::map_down_in_odometry(map);
  ASSERT_TRUE(after);
  EXPECT_TRUE(after->isApprox(-Eigen::Vector3d::UnitZ()));
  center->frame_id = FrameID::LIDAR;
  EXPECT_FALSE(gravity::map_down_in_odometry(map));
}

TEST(GravityOverlay, UsesOriginalCenterImuForColorAndLatestPoseForResidual) {
  SubMap map;
  auto center = std::make_shared<EstimationFrame>();
  center->frame_id = FrameID::IMU;
  const auto roll = [](double deg) {
    return Eigen::AngleAxisd(deg * M_PI / 180, Eigen::Vector3d::UnitX()).toRotationMatrix();
  };
  const auto down = -Eigen::Vector3d::UnitZ();
  center->T_world_imu = Eigen::Isometry3d(roll(3.0));
  map.frames.resize(3);
  map.odom_frames = {nullptr, center, nullptr};
  EXPECT_FALSE(gravity::observation(map));
  map.gravity = SubMap::GravityObservation{roll(-2.0) * down, Eigen::Matrix2d::Identity()};
  const auto sample = gravity::observation(map);
  ASSERT_TRUE(sample);
  EXPECT_NEAR(sample->correction, 1.0, 1e-8);
  EXPECT_NEAR(gravity::tilt(roll(2.0) * sample->local_down), 0.0, 1e-8);
  EXPECT_TRUE(gravity::inclination(down).isZero());
  EXPECT_NEAR(gravity::inclination(roll(1.0) * down).y(), 1.0, 1e-6);
  center->frame_id = FrameID::LIDAR;
  EXPECT_FALSE(gravity::observation(map));
  center->frame_id = FrameID::IMU;
  map.gravity->direction.setZero();
  EXPECT_FALSE(gravity::observation(map));
  map.odom_frames.resize(1);
  EXPECT_FALSE(gravity::observation(map));
}
}  // namespace
}  // namespace glim
