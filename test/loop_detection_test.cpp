#include <algorithm>
#include <gtest/gtest.h>
#include <glim/mapping/loop_detection.hpp>
#include <gtsam_points/config.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#ifdef GTSAM_POINTS_USE_CUDA
#include <cuda_runtime_api.h>
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>
#include <gtsam_points/types/point_cloud_gpu.hpp>
#endif

namespace glim {
namespace {
using Pose = Eigen::Isometry3d;
using Vector = Eigen::Vector3d;

LoopSnapshot::Node corner(bool ground_only = false, const Vector& offset = Vector::Zero()) {
  std::vector<Vector> points, normals;
  for (int x = 0; x < 63; ++x) {
    for (int y = 0; y < 40; ++y) {
      points.emplace_back(x * 0.2 - 7, y * 0.2 - 3, 0);
      normals.push_back(Vector::UnitZ());
      if (ground_only) continue;
      points.emplace_back(x * 0.2 - 7, 5, 0.1 * y);
      normals.push_back(Vector::UnitY());
      points.emplace_back(-7, x * 0.16 - 5, 0.1 * y);
      normals.push_back(Vector::UnitX());
    }
  }
  for (auto& p : points) p += offset;
  auto cloud = std::make_shared<gtsam_points::PointCloudCPU>(points);
  cloud->add_normals(normals);
  cloud->add_covs(std::vector<Eigen::Matrix3d>(points.size(), Eigen::Matrix3d::Identity()));
  auto voxels = std::make_shared<gtsam_points::GaussianVoxelMapCPU>(1.0);
  voxels->insert(*cloud);
  return {0, Pose::Identity(), cloud, cloud, voxels};
}

LoopSnapshot revisit(bool ground_only = false) {
  auto a = corner(ground_only);
  auto b = a;
  b.recording = 1;
  b.pose.translation() = Vector(0, 0, 14);
  LoopSnapshot map;
  map.nodes = {a, b};
  return map;
}

LoopSnapshot repeated_bays() {
  auto map = revisit();
  map.nodes[1].pose.translation() = Vector(14, 0, 0);
  // Identical corners in different bays admit a perfect but wrong alignment.
  // Two submaps from a third pass overlap both at the current poses.
  auto middle = map.nodes[0];
  middle.recording = 2;
  middle.pose.translation().x() = 7;
  map.nodes.push_back(middle);
  map.nodes.push_back(middle);
  const auto& voxels = middle.coarse;
  map.edges = {{0, 2, voxels}, {2, 1, voxels}, {3, 0, voxels}, {1, 3, voxels}};
  return map;
}

std::vector<MissingLoop> detect(const LoopSnapshot& map, double threshold = 0.2) {
  LoopSearch search;
  search.min_overlap = threshold;
  search.threads = 2;
  auto found = detect_missing_loops(map, search);
  EXPECT_EQ(search.percent, 100);
  EXPECT_EQ(search.progress().percent, 100);
  return found;
}

TEST(LoopDetection, ShowsPartialProgressAndResetsStageCounts) {
  LoopSearch search;
  EXPECT_EQ(search.progress().stage, "Preparing map snapshot");
  search.begin_stage("Checking existing constraints", 0, 10, 140000);
  search.advance(256);
  const auto checking = search.progress();
  EXPECT_EQ(checking.completed, 256);
  EXPECT_EQ(checking.total, 140000);
  EXPECT_GT(checking.percent, 0);
  EXPECT_LT(checking.percent, 1);
  search.begin_stage("Scanning submaps", 10, 25, 4000);
  EXPECT_EQ(search.progress().completed, 0);
#pragma omp parallel for num_threads(2)
  for (int i = 0; i < 4000; ++i) search.advance();
  const auto scanning = search.progress();
  EXPECT_EQ(scanning.completed, scanning.total);
  EXPECT_EQ(scanning.percent, 25);
  EXPECT_EQ(search.percent, 25);
}

TEST(LoopDetection, KeepsAllCandidatesAcrossBatchBoundaries) {
  auto a = corner();
  LoopSnapshot map;
  map.nodes.assign(513, a);
  a.recording = 1;
  map.nodes.push_back(a);
  const auto found = detect(map);
  ASSERT_EQ(found.size(), 1);
  EXPECT_EQ(found.front().pair_count, 513);
  // Only the last constraint has support, after two batches of lost levels.
  auto lost = corner(false, Vector(0, 0, 20)).coarse;
  for (int i = 0; i < 512; ++i) map.edges.push_back({i, 513, lost});
  map.edges.push_back({512, 513, a.coarse});
  EXPECT_TRUE(detect(map).empty());
}

#ifdef GTSAM_POINTS_USE_CUDA
TEST(LoopDetection, BatchesMixedGpuAndCpuConstraints) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";

  auto map = repeated_bays();
  const auto cloud = gtsam_points::PointCloudGPU::clone(*map.nodes[0].cloud);
  auto voxels = std::make_shared<gtsam_points::GaussianVoxelMapGPU>(1.0f);
  voxels->insert(*cloud);
  for (auto& node : map.nodes) node.sampled = cloud;
  // Mix directed GPU edges, a CPU edge and a relative pose in the same batch.
  map.edges.front().voxels = voxels;
  map.edges[1].voxels.reset();
  map.edges.back().voxels = voxels;
  EXPECT_TRUE(detect(map).empty());
  map.nodes[3].sampled = std::make_shared<gtsam_points::PointCloudGPU>(std::vector<Vector>{Vector::Zero()});
  std::reverse(map.edges.begin(), map.edges.end());
  EXPECT_EQ(detect(map).size(), 1);
}
#endif

TEST(LoopDetection, SolvesHeightAndPlanarDriftAfterLongTrip) {
  auto map = revisit();
  auto& b = map.nodes.back();
  b.recording = 0;
  b.pose.translation() = Vector(9, -8, -21);
  b.pose.linear() = Eigen::AngleAxisd(0.07, Vector::UnitZ()).toRotationMatrix();
  // The two poses alone do not establish that the trajectory returned.
  EXPECT_TRUE(detect(map).empty());
  auto remote = map.nodes.front();
  remote.pose.translation() = Vector(120, 0, 0);
  map.nodes.insert(map.nodes.begin() + 1, remote);
  const auto found = detect(map);
  ASSERT_EQ(found.size(), 1);
  const auto& c = found.front();
  EXPECT_EQ(c.target, 0);
  EXPECT_EQ(c.source, 2);
  EXPECT_EQ(c.kind, LoopKind::Manual);
  EXPECT_LT(c.target_from_source.translation().norm(), 0.02);
  EXPECT_LT(Eigen::AngleAxisd(c.target_from_source.linear()).angle(), 0.002);
}

TEST(LoopDetection, MergedRecordingsAndActiveConstraints) {
  auto map = revisit();
  const auto found = detect(map);
  ASSERT_EQ(found.size(), 1);
  EXPECT_EQ(found.front().kind, LoopKind::Manual);
  // A directed level which no longer matches cannot support the pair.
  map.edges.push_back({1, 0, map.nodes[1].coarse});
  EXPECT_EQ(detect(map).size(), 1);
  auto coarse = std::make_shared<gtsam_points::GaussianVoxelMapCPU>(32.0);
  coarse->insert(*map.nodes[0].cloud);
  map.edges.push_back({0, 1, coarse});
  EXPECT_TRUE(detect(map).empty());
  map.edges.back() = {1, 0, nullptr};
  EXPECT_TRUE(detect(map).empty());
}

TEST(LoopDetection, UsesCurrentFindOverlappingSubmapsThresholdAndDistance) {
  auto map = revisit();
  map.nodes[1].pose.translation().z() = 2;
  const double overlap = gtsam_points::overlap_auto(map.nodes[0].coarse, map.nodes[1].sampled, map.nodes[1].pose);
  ASSERT_GT(overlap, 0);
  ASSERT_LT(overlap, 1);
  const auto automatic = detect(map, overlap);
  ASSERT_EQ(automatic.size(), 1);
  EXPECT_EQ(automatic.front().kind, LoopKind::Overlapping);
  const auto strict = detect(map, overlap + 0.01);
  ASSERT_EQ(strict.size(), 1);
  EXPECT_EQ(strict.front().kind, LoopKind::Manual);
  map.max_distance = 1.0;
  const auto beyond = detect(map, overlap);
  ASSERT_EQ(beyond.size(), 1);
  EXPECT_EQ(beyond.front().kind, LoopKind::Manual);
}

TEST(LoopDetection, OneAlertForAThirdVisitToLinkedRecordings) {
  auto map = revisit();
  auto third = map.nodes[0];
  third.recording = 2;
  map.nodes.push_back(third);
  map.edges.push_back({0, 2, nullptr});
  EXPECT_EQ(detect(map).size(), 1);
  map.nodes[1] = {};
  EXPECT_TRUE(detect(map).empty());
}

TEST(LoopDetection, LocalCoverageStopsAtRecordingBoundary) {
  auto map = revisit();
  map.nodes[1].pose.translation().z() = 5;
  auto nearby = map.nodes[1];
  nearby.pose.translation().z() = 1;
  map.nodes.push_back(nearby);
  // Keep a single Find row for a region that also has a manual match.
  auto matches = detect(map);
  ASSERT_EQ(matches.size(), 1);
  EXPECT_EQ(matches.front().kind, LoopKind::Overlapping);
  map.edges.push_back({0, 2, nullptr});
  EXPECT_TRUE(detect(map).empty());
  // A constraint to another recording cannot cover this pass.
  map.nodes.back().recording = 2;
  EXPECT_EQ(detect(map).size(), 1);
}

TEST(LoopDetection, CoversThirtyMetresAlongEachPassAndStopsAtCuts) {
  auto map = revisit();
  map.nodes[1].pose.setIdentity();
  auto next = map.nodes[1];
  next.pose.translation().x() = 30;
  map.nodes.push_back(next);
  map.edges.push_back({2, 0, nullptr});
  EXPECT_TRUE(detect(map).empty());
  map.nodes[2].pose.translation().x() = 31;
  const auto distant = detect(map);
  ASSERT_EQ(distant.size(), 1);
  EXPECT_EQ(distant.front().kind, LoopKind::Overlapping);
  map.nodes[2].pose.translation().x() = 20;
  map.nodes.insert(map.nodes.begin() + 2, LoopSnapshot::Node{});
  map.edges[0].target = 3;
  EXPECT_EQ(detect(map).size(), 1);
}

TEST(LoopDetection, GroupsDensePairsAndRemovesOnlyTheConnectedRegion) {
  auto a = corner();
  auto b = a;
  b.recording = 1;
  auto far_a = a, far_b = b;
  far_a.pose.translation().x() = far_b.pose.translation().x() = 80;
  LoopSnapshot map;
  map.nodes = {a, a, far_a, b, b, b, far_b};
  auto found = detect(map);
  ASSERT_EQ(found.size(), 2);
  const auto& group = found.front();
  EXPECT_EQ(group.kind, LoopKind::Overlapping);
  EXPECT_EQ(group.pair_count, 6);
  EXPECT_EQ(group.target_range, (SubmapRange{0, 1}));
  EXPECT_EQ(group.source_range, (SubmapRange{3, 5}));
  map.edges.push_back({1, 4, a.coarse});
  found = detect(map);
  ASSERT_EQ(found.size(), 1);
  EXPECT_EQ(found.front().target, 2);
  EXPECT_EQ(found.front().source, 6);
}

TEST(LoopDetection, FindUsesItsOwnDistanceEvenBeyondRegistrationRadius) {
  auto map = revisit();
  map.nodes[1] = corner(false, Vector(-60, 0, 0));
  map.nodes[1].recording = 1;
  map.nodes[1].pose.translation().x() = 60;
  map.max_distance = 60;
  const auto found = detect(map);
  ASSERT_EQ(found.size(), 1);
  EXPECT_EQ(found.front().kind, LoopKind::Overlapping);
  map.max_distance = 59;
  EXPECT_TRUE(detect(map).empty());
}

TEST(LoopDetection, FindsDistantOverlapAtThresholdUsingSampledSource) {
  auto map = revisit();
  auto& source = map.nodes[1];
  source.pose.translation() = Vector(60, 0, 0);
  source.pose.linear() = Eigen::AngleAxisd(M_PI_2, Vector::UnitZ()).toRotationMatrix();
  // Only the farthest sampled point reaches the first submap.
  std::vector<Vector> samples(5, Vector::Zero());
  samples.back() = source.pose.inverse() * map.nodes.front().cloud->points[0].head<3>();
  source.sampled = std::make_shared<gtsam_points::PointCloudCPU>(samples);
  const auto overlap = gtsam_points::overlap_auto(map.nodes.front().coarse, source.sampled, source.pose);
  ASSERT_NEAR(overlap, 0.2, 1e-6);
  auto found = detect(map, overlap);
  ASSERT_EQ(found.size(), 1);
  EXPECT_EQ(found.front().kind, LoopKind::Overlapping);
  EXPECT_TRUE(detect(map, overlap + 0.01).empty());
}

TEST(LoopDetection, NearbyConnectionDoesNotHideVerifiedDriftFartherAlongPass) {
  auto map = revisit();
  auto connected = map.nodes.back();
  connected.pose.translation().x() = 15;
  map.nodes.push_back(connected);
  map.edges.push_back({0, 2, nullptr});
  const auto found = detect(map);
  ASSERT_EQ(found.size(), 1);
  EXPECT_EQ(found.front().kind, LoopKind::Manual);
  EXPECT_EQ(found.front().source, 1);
  map.nodes.back().pose.translation().x() = 6;
  EXPECT_TRUE(detect(map).empty());
}

TEST(LoopDetection, SkipsRepeatedBaysOnlyWithTwoDistinctSharedRevisits) {
  auto map = repeated_bays();
  EXPECT_TRUE(detect(map).empty());
  // Another level or direction on the same pair is not a second bridge.
  map.edges.back() = {1, 2, map.nodes[1].coarse};
  const auto found = detect(map);
  ASSERT_EQ(found.size(), 1);
  EXPECT_EQ(found.front().kind, LoopKind::Manual);
  EXPECT_EQ(found.front().target, 0);
  EXPECT_EQ(found.front().source, 1);

  map = repeated_bays();
  map.nodes[2].recording = map.nodes[3].recording = 1;
  EXPECT_EQ(detect(map).size(), 1);  // Ordinary along-track edges do not count.
}

TEST(LoopDetection, SharedRevisitNeedsSupportOnTheActiveLevel) {
  auto map = repeated_bays();
  map.edges.back().voxels = corner(false, Vector(0, 0, 20)).coarse;
  EXPECT_EQ(detect(map).size(), 1);

  // Even 100% overlap is weak evidence when there is only one sample.
  map = repeated_bays();
  map.nodes[3].sampled = std::make_shared<gtsam_points::PointCloudCPU>(std::vector<Vector>{Vector::Zero()});
  EXPECT_EQ(detect(map).size(), 1);
  map.edges.push_back({3, 1, map.nodes[3].coarse});
  EXPECT_TRUE(detect(map).empty());
}

TEST(LoopDetection, ChecksCoarseOverlapForRefinedRevisits) {
  auto map = repeated_bays();
  auto fine = std::make_shared<gtsam_points::GaussianVoxelMapCPU>(0.1);
  fine->insert(*map.nodes[1].cloud);
  map.edges.back().voxels = fine;

  // Only the first 32 samples hit the fine grid. The others are within
  // the same coarse voxel but clear of the floor and both walls.
  std::vector<Vector> samples(32, Vector::Zero());
  samples.resize(256, Vector::Constant(0.15));
  map.nodes[3].sampled = std::make_shared<gtsam_points::PointCloudCPU>(samples);
  EXPECT_TRUE(detect(map).empty());
  map.nodes[1].coarse = fine;
  EXPECT_EQ(detect(map).size(), 1);
}

TEST(LoopDetection, SharedRevisitsDoNotHideFindOverlappingSubmaps) {
  auto map = repeated_bays();
  map.nodes[1].pose.setIdentity();
  const auto found = detect(map);
  ASSERT_EQ(found.size(), 1);
  EXPECT_EQ(found.front().kind, LoopKind::Overlapping);
}

TEST(LoopDetection, LostExistingLevelCannotBeReaddedByFind) {
  auto map = revisit();
  map.nodes[1].pose.setIdentity();
  map.edges.push_back({0, 1, corner(false, Vector(0, 0, 20)).coarse});
  const auto found = detect(map);
  ASSERT_EQ(found.size(), 1);
  EXPECT_EQ(found.front().kind, LoopKind::Manual);
}

TEST(LoopDetection, NoDetectionOnGroundOnlyOrAfterCancellation) {
  EXPECT_TRUE(detect(revisit(true)).empty());
  LoopSearch search;
  search.cancel = true;
  EXPECT_TRUE(detect_missing_loops(revisit(), search).empty());
  EXPECT_LT(search.progress().percent, 100);
}
}  // namespace
}  // namespace glim
