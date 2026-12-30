#include <gtest/gtest.h>

#include <limits>
#include <boost/filesystem.hpp>
#include <glim/mapping/geometry_history.hpp>
#include <glim/odometry/async_odometry_estimation.hpp>
#include <glim/odometry/odometry_health.hpp>
#include <glim/util/config.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace glim {
namespace {
using State = GeometryState;
using Vector = Eigen::Vector3d;

ScanGeometry sample(float xx, float yy, float zz, float xy = 0) {
  ScanGeometry scan;
  scan.upper[15] = xx;
  scan.upper[16] = xy;
  scan.upper[18] = yy;
  scan.upper[20] = zz;
  return scan;
}

const auto normal = sample(200, 200, 600);
const auto single = sample(5, 100, 895);
const auto dual = sample(20, 20, 960);
const auto sparse = sample(0, 0, 499);

TEST(ScanGeometry, LeveledAtLidarOriginWithUnitNormals) {
  EstimationFrame frame;
  frame.frame_id = FrameID::IMU;
  frame.T_lidar_imu.setIdentity();
  frame.T_lidar_imu.translation() = Vector(-1, 0, 0);
  frame.T_world_imu.setIdentity();
  frame.T_world_imu.linear() = Eigen::AngleAxisd(0.4, Vector::UnitX()).toRotationMatrix();
  frame.T_world_imu.translation() = Vector(15, 3, 4);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  auto cloud = std::make_shared<gtsam_points::PointCloudCPU>(std::vector<Vector>{{2, 2, 3}, {0, 0, 0}, {nan, 0, 0}, {1, 1, 1}});
  cloud->add_normals(std::vector<Vector>{{0, 2, 0}, {0, 0, 0}, {1, 0, 0}, {nan, 0, 0}});
  frame.frame = cloud;
  const auto scan = ScanGeometry::compute(frame, frame.T_world_imu.linear() * Vector(0, 0, -9.81));
  ASSERT_EQ(scan.normal_count(), 1);
  const double j[] = {-3, 0, 1, 0, 1, 0};
  int k = 0;
  for (int r = 0; r < 6; ++r) {
    for (int c = r; c < 6; ++c) EXPECT_NEAR(scan.upper[k++], j[r] * j[c], 1e-6);
  }
}

TEST(ScanGeometry, NormalizedHorizontalSpectrumIncludesOffDiagonal) {
  const auto lambda = sample(150, 150, 700, -140).horizontal_eigenvalues();
  EXPECT_DOUBLE_EQ(lambda.x(), 0.01);
  EXPECT_DOUBLE_EQ(lambda.y(), 0.29);
  EXPECT_TRUE(ScanGeometry{}.horizontal_eigenvalues().isZero());
}

TEST(ScanGeometry, WeakDirectionFollowsTheSmallerEigenvalue) {
  const auto axis = sample(150, 150, 700, -140).weak_horizontal_direction();
  ASSERT_TRUE(axis);
  EXPECT_NEAR(std::abs(axis->dot(Eigen::Vector2d(1, 1).normalized())), 1., 1e-12);
  EXPECT_FALSE(normal.weak_horizontal_direction());
  EXPECT_FALSE(ScanGeometry{}.weak_horizontal_direction());
}

TEST(HorizontalConstraints, FlatGroundIsOneTangentUnitOnBothAxes) {
  const auto axes = HorizontalConstraints::compute(sample(0, 0, 1000), 500 * Eigen::Matrix2d::Identity(), 1000, {0.001, 1, 1});
  ASSERT_TRUE(axes);
  EXPECT_DOUBLE_EQ(axes->strong.strength, 1);
  EXPECT_DOUBLE_EQ(axes->weak.strength, 1);
  EXPECT_DOUBLE_EQ(axes->strong.tangent_fraction, 1);
  EXPECT_DOUBLE_EQ(axes->weak.tangent_fraction, 1);
  EXPECT_DOUBLE_EQ(axes->full_scale, 1000);
}

TEST(HorizontalConstraints, UsesMatchedPrincipalAxesAndNormalizesByMatchCount) {
  // Wall normal at 45 degrees. Rescaling the covariance and the match
  // count by the same factor leaves the summed Hessian unchanged.
  Eigen::Matrix2d h;
  h << 250250, 249750, 249750, 250250;
  const auto wall = sample(500, 500, 0, 500);
  for (int k : {1, 2}) {
    const auto axes = HorizontalConstraints::compute(wall, h, 1000 * k, Vector(0.001, 1, 1) * k);
    ASSERT_TRUE(axes);
    EXPECT_NEAR(axes->strong.strength, 1000, 1e-9);
    EXPECT_NEAR(axes->weak.strength, 1, 1e-9);
    EXPECT_NEAR(axes->strong.tangent_fraction, 0, 1e-9);
    EXPECT_NEAR(axes->weak.tangent_fraction, 1, 1e-9);
    EXPECT_NEAR(axes->weak_direction.norm(), 1, 1e-9);
    EXPECT_NEAR(axes->weak_direction.dot(Eigen::Vector2d(1, 1)), 0, 1e-9);
  }
  h << 1000, 0, 0, 2000;
  const auto axes = HorizontalConstraints::compute(wall, h, 1000, {0.001, 1, 1});
  ASSERT_TRUE(axes);
  EXPECT_DOUBLE_EQ(axes->strong.strength, 4);
  EXPECT_DOUBLE_EQ(axes->weak.strength, 2);
  EXPECT_NEAR(std::abs(axes->weak_direction.x()), 1, 1e-9);
  EXPECT_NEAR(axes->strong.tangent_fraction, 0.125, 1e-9);
  EXPECT_NEAR(axes->weak.tangent_fraction, 0.25, 1e-9);
}

TEST(HorizontalConstraints, MissingOrInvalidInputsHaveNoReading) {
  const Vector plane(0.001, 1, 1);
  Eigen::Matrix2d h = Eigen::Matrix2d::Identity();
  EXPECT_FALSE(HorizontalConstraints::compute(normal, h, 0, plane));
  EXPECT_FALSE(HorizontalConstraints::compute({}, h, 2, plane));
  EXPECT_FALSE(HorizontalConstraints::compute(normal, h, 2, {1, 1, 1}));
  h(0, 0) = 0;
  EXPECT_FALSE(HorizontalConstraints::compute(normal, h, 2, plane));
  h(0, 0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(HorizontalConstraints::compute(normal, h, 2, plane));
}

TEST(GeometryMonitor, MixedWeakDirectionsUpgradeAndRecoverOnScanTime) {
  GeometryMonitor m;
  m.update(10, single);
  m.update(10.3, sample(100, 5, 895));
  m.update(10.8, dual);
  EXPECT_EQ(m.state(), State::Normal);
  m.update(11, dual);
  ASSERT_EQ(m.state(), State::Single);
  EXPECT_DOUBLE_EQ(m.since(), 10);
  m.update(11.79, dual);
  EXPECT_EQ(m.state(), State::Single);
  m.update(11.8, dual);
  ASSERT_EQ(m.state(), State::Dual);
  EXPECT_DOUBLE_EQ(m.since(), 10.8);
  EXPECT_NEAR(m.duration(), 1.8, 1e-8);
  m.update(12, single);
  m.update(12.4, single);
  EXPECT_EQ(m.state(), State::Dual);
  m.update(12.5, single);
  ASSERT_EQ(m.state(), State::Single);
  EXPECT_DOUBLE_EQ(m.since(), 12);
  EXPECT_DOUBLE_EQ(m.duration(), 2.5);
  m.update(13, normal);
  m.update(13.4, sample(12, 100, 888));
  m.update(13.5, normal);
  EXPECT_EQ(m.state(), State::Single);
  m.update(14, normal);
  EXPECT_EQ(m.state(), State::Normal);
  EXPECT_DOUBLE_EQ(m.since(), 13.5);
}

TEST(GeometryMonitor, DualTakesPriorityEvenWithOneExtremelyWeakAxis) {
  GeometryMonitor m;
  m.update(1, sample(0, 25, 475));
  m.update(2, sample(0, 25, 475));
  ASSERT_EQ(m.state(), State::Dual);
  m.update(2.2, sample(75, 75, 850));
  m.update(3.2, sample(75, 75, 850));
  EXPECT_EQ(m.state(), State::Dual);
  m.update(3.3, normal);
  m.update(3.8, normal);
  EXPECT_EQ(m.state(), State::Normal);
}

TEST(GeometryMonitor, SparseScansBreakPendingTimersAndHoldConfirmedWarnings) {
  GeometryMonitor m;
  m.update(0, single);
  m.update(0.9, sparse);
  m.update(1, single);
  m.update(1.9, single);
  EXPECT_EQ(m.state(), State::Normal);
  m.update(2, single);
  m.update(2.1, dual);
  m.update(3, sparse);
  m.update(3.1, dual);
  EXPECT_EQ(m.state(), State::Single);
  m.update(3.2, sparse);
  m.update(4.2, sparse);
  ASSERT_EQ(m.state(), State::Insufficient);
  EXPECT_DOUBLE_EQ(m.since(), 3.2);
  m.update(5, dual);
  m.update(5.4, dual);
  EXPECT_EQ(m.state(), State::Insufficient);
  m.update(5.5, dual);
  EXPECT_EQ(m.state(), State::Normal);
  m.update(6, dual);
  EXPECT_EQ(m.state(), State::Dual);
  EXPECT_DOUBLE_EQ(m.since(), 5);
}

TEST(GeometryMonitor, SkippedEmptyScanInterruptsUpgradeAndRecovery) {
  GeometryMonitor monitor;
  monitor.update(0, single);
  monitor.update(1, single);
  monitor.update(1.1, dual);
  auto after_gap = dual;
  after_gap.after_empty_scan = true;
  monitor.update(2.1, after_gap);
  EXPECT_EQ(monitor.state(), State::Single);
  monitor.update(3.1, dual);
  EXPECT_EQ(monitor.state(), State::Dual);
  monitor.update(3.2, normal);
  after_gap = normal;
  after_gap.after_empty_scan = true;
  monitor.update(3.7, after_gap);
  EXPECT_EQ(monitor.state(), State::Dual);
  monitor.update(4.2, normal);
  EXPECT_EQ(monitor.state(), State::Normal);
  EXPECT_DOUBLE_EQ(monitor.since(), 3.7);
}

EstimationFrame::Ptr make_frame(int id, double stamp) {
  auto frame = std::make_shared<EstimationFrame>();
  frame->stamp = stamp;
  frame->id = id;
  frame->frame_id = FrameID::IMU;
  frame->T_lidar_imu.setIdentity();
  frame->T_world_imu.setIdentity();
  frame->T_world_lidar.setIdentity();
  frame->v_world_imu.setZero();
  frame->imu_bias.setZero();
  return frame;
}

SubMap::Ptr make_submap(int first, int last, const ScanGeometry* scan) {
  auto map = std::make_shared<SubMap>();
  map->T_world_origin.setIdentity();
  map->T_origin_endpoint_L.setIdentity();
  map->T_origin_endpoint_R.setIdentity();
  for (int i = first; i <= last; ++i) {
    auto frame = make_frame(i, i * 0.1);
    if (scan) frame->custom_data[ScanGeometry::key] = std::make_shared<ScanGeometry>(*scan);
    map->frames.push_back(frame);
    map->odom_frames.push_back(frame);
  }
  return map;
}

TEST(GeometryHistory, BackdatesPhasesAcrossSubmapsAndSeparatesSparseData) {
  const auto history = analyze_geometry(
    {make_submap(0, 7, &single), make_submap(8, 20, &dual), make_submap(21, 30, &single), make_submap(31, 45, &sparse), make_submap(46, 52, &normal)}, {}, {});
  ASSERT_TRUE(history.available);
  ASSERT_EQ(history.intervals.size(), 2);
  const auto& event = history.intervals.front();
  EXPECT_DOUBLE_EQ(event.start, 0);
  EXPECT_DOUBLE_EQ(event.end, 3.1);
  EXPECT_DOUBLE_EQ(event.single_seconds, 1.8);
  EXPECT_DOUBLE_EQ(event.dual_seconds, 1.3);
  EXPECT_EQ(event.peak, State::Dual);
  ASSERT_EQ(event.runs.size(), 3);
  EXPECT_EQ(event.runs[1].first, 0);
  EXPECT_EQ(event.runs[1].last, 12);
  EXPECT_EQ(history.submap_peaks, (std::vector<State>{State::Single, State::Dual, State::Single, State::Insufficient, State::Normal}));
  EXPECT_EQ(history.intervals.back().peak, State::Insufficient);
  EXPECT_DOUBLE_EQ(history.intervals.back().start, 3.1);
  EXPECT_DOUBLE_EQ(history.intervals.back().end, 4.6);
}

TEST(GeometryHistory, SparseSamplingCanConfirmTwoPhasesAtOnce) {
  const auto history = analyze_geometry({make_submap(0, 0, &single), make_submap(2, 2, &dual), make_submap(12, 12, &dual)}, {}, {});
  ASSERT_EQ(history.intervals.size(), 1);
  EXPECT_DOUBLE_EQ(history.intervals.front().single_seconds, 0.2);
  EXPECT_DOUBLE_EQ(history.intervals.front().dual_seconds, 1);
}

TEST(GeometryHistory, RecoveryEntryAndUpgradeConfirmedTogetherMatchLiveDuration) {
  const std::vector<SubMap::ConstPtr> maps = {
    make_submap(0, 10, &sparse), make_submap(11, 11, &single), make_submap(12, 12, &dual), make_submap(22, 22, &dual)};
  GeometryMonitor live;
  for (const auto& map : maps) {
    for (const auto& frame : map->frames) live.update(frame->stamp, *frame->get_custom_data<ScanGeometry>(ScanGeometry::key));
  }
  ASSERT_EQ(live.state(), State::Dual);
  EXPECT_DOUBLE_EQ(live.duration(), 1.1);
  const auto history = analyze_geometry(maps, {}, {});
  ASSERT_EQ(history.intervals.size(), 2u);
  EXPECT_DOUBLE_EQ(history.intervals[0].end, 1.1);
  const auto& event = history.intervals[1];
  EXPECT_DOUBLE_EQ(event.start, live.interval_since());
  EXPECT_DOUBLE_EQ(event.end - event.start, live.duration());
  EXPECT_NEAR(event.single_seconds, 0.1, 1e-9);
  EXPECT_DOUBLE_EQ(event.dual_seconds, 1.0);
  EXPECT_EQ(event.runs.front().submap, 1);
  EXPECT_EQ(history.submap_peaks[1], State::Single);
}

TEST(GeometryHistory, DowngradeAndRecoveryConfirmedTogetherKeepTheirOwnStartTimes) {
  const auto history = analyze_geometry(
    {make_submap(0, 10, &dual), make_submap(11, 11, &single), make_submap(12, 15, &normal), make_submap(17, 17, &normal)}, {}, {});
  ASSERT_EQ(history.intervals.size(), 1u);
  const auto& event = history.intervals.front();
  EXPECT_DOUBLE_EQ(event.end, 1.2);
  EXPECT_DOUBLE_EQ(event.dual_seconds, 1.1);
  EXPECT_NEAR(event.single_seconds, 0.1, 1e-9);
  EXPECT_EQ(history.submap_peaks[1], State::Single);
}

TEST(GeometryHistory, DistinguishesSeparateWarningsWithinOneSubmap) {
  auto map = make_submap(0, 1, &normal);
  for (const auto& part : {make_submap(2, 14, &single), make_submap(15, 20, &normal), make_submap(21, 32, &dual)}) {
    map->frames.insert(map->frames.end(), part->frames.begin(), part->frames.end());
  }
  const auto history = analyze_geometry({map}, {}, {});
  ASSERT_EQ(history.intervals.size(), 2);
  EXPECT_EQ(history.intervals.front().runs.front().first, 2);
  EXPECT_EQ(history.intervals.front().runs.front().last, 14);
  EXPECT_DOUBLE_EQ(history.intervals.front().end, 1.5);
  EXPECT_EQ(history.intervals.back().runs.front().first, 21);
  EXPECT_EQ(history.submap_peaks[0], State::Dual);
}

TEST(GeometryHistory, PruningMissingScansAndRecordingBoundariesBreakContinuity) {
  const auto a = make_submap(0, 6, &single);
  const auto b = make_submap(7, 7, &single);
  const auto c = make_submap(8, 15, &single);
  const auto legacy = make_submap(7, 7, nullptr);
  EXPECT_FALSE(analyze_geometry({legacy}, {}, {}).available);
  EXPECT_EQ(analyze_geometry({a, b, c}, {}, {0, 0, 0}).intervals.size(), 1);
  EXPECT_TRUE(analyze_geometry({a, b, c}, {0, 1, 0}, {}).intervals.empty());
  EXPECT_TRUE(analyze_geometry({a, b, c}, {}, {0, 0, 1}).intervals.empty());
  EXPECT_TRUE(analyze_geometry({a, legacy, c}, {}, {}).intervals.empty());
  EXPECT_TRUE(analyze_geometry({a, a}, {}, {}).intervals.empty());
  const auto history = analyze_geometry({legacy, make_submap(8, 21, &single)}, {}, {});
  ASSERT_EQ(history.intervals.size(), 1);
  EXPECT_DOUBLE_EQ(history.intervals.front().end, 2.1);
}

TEST(ScanGeometry, SkippedEmptyScansBreakConfirmationThroughArchiveRoundTrip) {
  namespace fs = boost::filesystem;
  GlobalConfig::instance((fs::path(__FILE__).parent_path().parent_path() / "config").string());
  // Use the real async worker and a fixed wall normal without running a scan matcher.
  struct WallOdometry : OdometryEstimationBase {
    int next_id = 0;
    EstimationFrame::ConstPtr insert_frame(const PreprocessedFrame::Ptr& raw, std::vector<EstimationFrame::ConstPtr>& marginalized) override {
      auto frame = make_frame(next_id++, raw->stamp);
      frame->raw_frame = raw;
      auto cloud = std::make_shared<gtsam_points::PointCloudCPU>(raw->points);
      cloud->add_normals(std::vector<Vector>(raw->size(), Vector::UnitX()));
      frame->frame = cloud;
      frame->custom_data[ScanGeometry::key] = std::make_shared<ScanGeometry>(ScanGeometry::compute(*frame, -Vector::UnitZ()));
      marginalized.push_back(frame);
      return frame;
    }
  };
  auto health = std::make_shared<OdometryHealth>();
  AsyncOdometryEstimation worker(std::make_shared<WallOdometry>(), false, health);
  for (int i = 0; i <= 11; ++i) {
    auto raw = std::make_shared<PreprocessedFrame>();
    raw->stamp = raw->scan_end_time = i * 0.1;
    if (i == 0 || i >= 10) raw->points.assign(500, Eigen::Vector4d::Ones());
    worker.insert_frame(raw);
  }
  worker.join();
  ASSERT_TRUE(health->error().empty()) << health->error();
  auto map = std::make_shared<SubMap>();
  map->T_world_origin.setIdentity();
  map->T_origin_endpoint_L.setIdentity();
  map->T_origin_endpoint_R.setIdentity();
  worker.get_results(map->odom_frames, map->frames);
  ASSERT_EQ(map->frames.size(), 3u);
  GeometryMonitor live;
  for (size_t i = 0; i < map->frames.size(); ++i) {
    const auto& frame = map->frames[i];
    const auto* scan = frame->get_custom_data<ScanGeometry>(ScanGeometry::key);
    ASSERT_TRUE(scan);
    EXPECT_EQ(scan->after_empty_scan, i == 1);
    live.update(frame->stamp, *scan);
    EXPECT_EQ(live.state(), State::Normal);
  }
  const auto path = fs::temp_directory_path() / fs::unique_path();
  auto cloud = std::make_shared<gtsam_points::PointCloudCPU>(std::vector<Vector>{{1, 2, 3}});
  cloud->add_covs(std::vector<Eigen::Matrix3d>{Eigen::Matrix3d::Identity()});
  map->frame = cloud;
  map->drop_frame_points();
  map->save(path.string());
  const auto loaded = SubMap::load(path.string());
  fs::remove_all(path);
  ASSERT_TRUE(loaded);
  const auto history = analyze_geometry({loaded}, {}, {});
  ASSERT_TRUE(history.available);
  EXPECT_TRUE(history.intervals.empty());
}

TEST(ScanGeometry, SurvivesCompactionAndArchiveRoundTrip) {
  namespace fs = boost::filesystem;
  const auto path = fs::temp_directory_path() / fs::unique_path();
  const auto file = path / "scan_geometry_v1.bin";
  auto map = make_submap(0, 10, &single);
  auto cloud = std::make_shared<gtsam_points::PointCloudCPU>(std::vector<Vector>{{1, 2, 3}});
  cloud->add_normals(std::vector<Vector>{Vector::UnitZ()});
  cloud->add_covs(std::vector<Eigen::Matrix3d>{Eigen::Matrix3d::Identity()});
  map->frame = cloud;
  map->drop_frame_points();
  map->save(path.string());
  EXPECT_EQ(fs::file_size(file), 11 * 21 * sizeof(float));
  const auto loaded = SubMap::load(path.string());
  ASSERT_TRUE(loaded);
  const auto* scan = loaded->odom_frames.back()->get_custom_data<ScanGeometry>(ScanGeometry::key);
  ASSERT_TRUE(scan);
  EXPECT_EQ(scan->upper, single.upper);
  EXPECT_EQ(analyze_geometry({loaded}, {}, {}).intervals.size(), 1);

  fs::resize_file(file, 84);
  const auto damaged = SubMap::load(path.string());
  ASSERT_TRUE(damaged);
  EXPECT_FALSE(analyze_geometry({damaged}, {}, {}).available);
  damaged->save(path.string());
  EXPECT_FALSE(fs::exists(file));
  EXPECT_FALSE(analyze_geometry({SubMap::load(path.string())}, {}, {}).available);
  map->frames.back() = damaged->frames.back();
  EXPECT_NO_THROW(map->save(path.string()));
  EXPECT_FALSE(fs::exists(file));
  fs::remove_all(path);
}
}  // namespace
}  // namespace glim
