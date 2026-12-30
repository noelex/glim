#include <glim/odometry/scan_matching_weight.hpp>

#include <gtest/gtest.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>

namespace {
struct Scan : glim::ScanMatchingWeight {
  using ScanMatchingWeight::scale_linearization;
};

TEST(ScanMatchingWeight, FixedTarget) {
  const gtsam::Vector6 v = gtsam::Vector6::Ones();
  auto factor = gtsam::make_shared<gtsam::HessianFactor>(0, v * v.transpose(), v, 1.);
  gtsam::Values values;
  values.insert(0, gtsam::Pose3());
  Scan scan;
  const auto z = Eigen::Vector3d::UnitZ();
  EXPECT_EQ(scan.scale_linearization(factor, values, z), factor);
  EXPECT_THROW(scan.set_planar_information_scale(0.), std::invalid_argument);
  EXPECT_THROW(scan.set_planar_information_scale(1.1), std::invalid_argument);
  EXPECT_THROW(scan.set_planar_information_scale(NAN), std::invalid_argument);

  scan.set_planar_information_scale(.001);
  const auto h = scan.scale_linearization(factor, values, z)->augmentedInformation();
  const bool planar[] = {false, false, true, true, true, false, false};
  for (int i = 0; i < 7; ++i) {
    for (int j = 0; j < 7; ++j) {
      EXPECT_DOUBLE_EQ(h(i, j), planar[i] || planar[j] ? .001 : 1.);
    }
  }
}

TEST(ScanMatchingWeight, SingleAxisScalesOnlyWeakTranslationAndItsCrossTerms) {
  const gtsam::Vector6 v = gtsam::Vector6::Ones();
  auto factor = gtsam::make_shared<gtsam::HessianFactor>(0, v * v.transpose(), v, 1.);
  gtsam::Values values;
  values.insert(0, gtsam::Pose3());
  Scan scan;
  EXPECT_THROW(scan.set_planar_information_scale(.001, Eigen::Vector2d(0., 0.)), std::invalid_argument);
  scan.set_planar_information_scale(.001, Eigen::Vector2d(0., 1.));
  const auto h = scan.scale_linearization(factor, values, -Eigen::Vector3d::UnitZ())->augmentedInformation();
  for (int i = 0; i < 7; ++i) {
    for (int j = 0; j < 7; ++j) {
      EXPECT_DOUBLE_EQ(h(i, j), i == 4 || j == 4 ? .001 : 1.);
    }
  }
}

TEST(ScanMatchingWeight, BothPosesFollowGravityOnRelinearization) {
  const gtsam::Matrix6 id = gtsam::Matrix6::Identity();
  const gtsam::Vector6 zero = gtsam::Vector6::Zero();
  auto factor = gtsam::make_shared<gtsam::HessianFactor>(1, 2, id, -id, zero, id, zero, 0.);
  Scan single, dual;
  single.set_planar_information_scale(.01, Eigen::Vector2d(.6, .8));
  dual.set_planar_information_scale(.01);
  const auto tilt = gtsam::Rot3::Rx(.45);
  const auto down = tilt.rotate(-Eigen::Vector3d::UnitZ());
  const auto weak = tilt.rotate(Eigen::Vector3d(.6, .8, 0.));
  const auto strong = tilt.rotate(Eigen::Vector3d(-.8, .6, 0.));
  for (double pitch : {0., .5}) {
    gtsam::Values values;
    values.insert(1, gtsam::Pose3(gtsam::Rot3::RzRyRx(.2, pitch, .8), gtsam::Point3::Zero()));
    values.insert(2, gtsam::Pose3(gtsam::Rot3::RzRyRx(-.4, -.1, .2), gtsam::Point3::Zero()));
    const auto h_single = single.scale_linearization(factor, values, down)->augmentedInformation();
    const auto h_dual = dual.scale_linearization(factor, values, down)->augmentedInformation();
    for (int i : {0, 1}) {
      const auto r = values.at<gtsam::Pose3>(i + 1).rotation();
      for (int j : {0, 1}) {
        const auto s = values.at<gtsam::Pose3>(j + 1).rotation();
        for (const auto& direction : {weak, strong, down}) {
          const auto a = r.unrotate(direction);
          const auto b = s.unrotate(direction);
          const double raw = (i == j ? 1. : -1.) * a.dot(b);
          const auto project = [&](const gtsam::Matrix& h, int offset) {
            return a.dot(h.block<3, 3>(6 * i + offset, 6 * j + offset) * b);
          };
          EXPECT_NEAR(project(h_single, 0), raw, 1e-12);
          EXPECT_NEAR(project(h_single, 3), raw * (direction == weak ? .01 : 1.), 1e-12);
          EXPECT_NEAR(project(h_dual, 0), raw * (direction == down ? .01 : 1.), 1e-12);
          EXPECT_NEAR(project(h_dual, 3), raw * (direction == down ? 1. : .01), 1e-12);
        }
      }
    }
  }
}

}  // namespace
