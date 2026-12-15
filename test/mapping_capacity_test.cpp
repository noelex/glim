#include "mapping_capacity.hpp"

#include <gtest/gtest.h>
#include <limits>

namespace glim {
namespace {

TEST(MappingCapacity, StartupAndUnavailableMemory) {
  MappingCapacity estimate({15, 0.2, 100});
  EXPECT_FALSE(estimate.remaining_distance());
  estimate.update_memory(850, 1000);
  EXPECT_DOUBLE_EQ(estimate.remaining_distance().value(), 24);
  EXPECT_FALSE(estimate.remaining_seconds());
  estimate.update_memory(100, 1000);
  EXPECT_EQ(estimate.remaining_distance(), 0);
  estimate.update_memory(0, 0);
  EXPECT_FALSE(estimate.remaining_distance());
}

TEST(MappingCapacity, ReservesFivePercentCappedAt512MiB) {
  constexpr size_t mib = 1024 * 1024;
  // One 1 MiB submap per meter, counting only whole submaps.
  MappingCapacity small({1, 1, mib});
  small.update_memory(1024 * mib, 4096 * mib);
  EXPECT_EQ(small.remaining_distance(), 819);

  MappingCapacity large({1, 1, mib});
  large.update_memory(513 * mib, 16384 * mib);
  EXPECT_EQ(large.remaining_distance(), 1);
  large.update_memory(512 * mib, 16384 * mib);
  EXPECT_EQ(large.remaining_distance(), 0);
  large.update_memory(511 * mib, 16384 * mib);
  EXPECT_EQ(large.remaining_distance(), 0);
}

TEST(MappingCapacity, UsesMeasuredBytesWhenThereIsNoPointLimit) {
  MappingCapacity estimate({10, 1, 0});
  estimate.update_memory(850, 1000);
  EXPECT_FALSE(estimate.remaining_distance());
  estimate.add_submap(200);
  estimate.update_memory(850, 1000);
  EXPECT_EQ(estimate.remaining_distance(), 40);
  estimate.add_submap(600);
  estimate.update_memory(850, 1000);
  EXPECT_EQ(estimate.remaining_distance(), 20);
}

TEST(MappingCapacity, AccountsForLagAndPartiallyFilledSubmapsOnce) {
  MappingCapacity estimate({4, 1, 100});
  estimate.update_memory(850, 1000);
  for (int i = 0; i <= 8; ++i) estimate.add_odometry(i, {double(i), 0});
  // Eight meters walked, with only the first two processed by submapping.
  estimate.add_keyframe(1);
  estimate.add_keyframe(2);
  estimate.update_memory(850, 1000);
  EXPECT_EQ(estimate.remaining_distance(), 24);
  estimate.add_keyframe(3);
  estimate.add_keyframe(4);
  estimate.update_memory(850, 1000);
  EXPECT_EQ(estimate.remaining_distance(), 24);
  estimate.add_submap(100);
  estimate.update_memory(750, 1000);
  EXPECT_EQ(estimate.remaining_distance(), 24);
  estimate.add_keyframe(8);
  estimate.update_memory(750, 1000);
  EXPECT_GT(estimate.remaining_distance(), 24);
  EXPECT_LT(estimate.remaining_distance(), 27);
  estimate.update_memory(150, 1000);
  EXPECT_EQ(estimate.remaining_distance(), 3);
}

TEST(MappingCapacity, BacklogBeyondHistoryDoesNotInflateSpacing) {
  MappingCapacity estimate({15, 1, 100});
  for (int i = 0; i <= 270; ++i) estimate.add_odometry(i, {double(i), 0});
  // Only the last 120 seconds of odometry remain when the backend catches up.
  for (int i = 1; i <= 270; ++i) {
    estimate.add_keyframe(i);
    if (i % 15 == 0) estimate.add_submap(100);
  }
  estimate.update_memory(850, 1000);
  EXPECT_EQ(estimate.distance(), 270);
  EXPECT_DOUBLE_EQ(estimate.remaining_distance().value(), 120);
}

TEST(MappingCapacity, ResumesLearningAtNextCompleteBlockAfterHistoryExpires) {
  MappingCapacity estimate({2, 1, 100});
  estimate.add_odometry(0, {0, 0});
  for (int i = 1; i <= 6; ++i) {
    estimate.add_odometry(i, {2.0 * i, 0});
    if (i <= 2) estimate.add_keyframe(i);
  }
  // Pause long enough that keyframes 3 through 5 lose their odometry.
  for (int t = 7; t <= 126; ++t) estimate.add_odometry(t, {12, 0});
  for (int i = 3; i <= 6; ++i) estimate.add_keyframe(i);
  estimate.add_odometry(127, {14, 0});
  estimate.add_keyframe(127);
  estimate.add_odometry(128, {16, 0});
  estimate.add_keyframe(128);
  estimate.add_submap(100);
  estimate.add_submap(100);
  estimate.update_memory(850, 1000);
  // Four pending keyframes leave 12 slots. The seed and two complete blocks
  // give (1 + 2 + 2) / 3 meters per slot.
  EXPECT_DOUBLE_EQ(estimate.remaining_distance().value(), 20);
}

TEST(MappingCapacity, LearnsActualSpacingAndTracksRetracedPath) {
  MappingCapacity estimate({2, 1, 100});
  estimate.add_odometry(0, {0, 0});
  estimate.add_odometry(1, {2, 0});
  estimate.add_keyframe(1);
  estimate.add_odometry(2, {0, 0});
  estimate.add_keyframe(2);
  estimate.update_memory(850, 1000);
  EXPECT_EQ(estimate.distance(), 4);
  // One observed submap at 2 m/keyframe and the initial 1 m/keyframe.
  EXPECT_EQ(estimate.remaining_distance(), 21);
}

TEST(MappingCapacity, OnlyMovingTimeContributesToSpeed) {
  MappingCapacity estimate({10, 1, 100});
  estimate.update_memory(850, 1000);
  for (int i = 0; i <= 30; ++i) estimate.add_odometry(i, {i % 2 * 0.01, 0});
  EXPECT_EQ(estimate.distance(), 0);
  EXPECT_FALSE(estimate.remaining_seconds());
  estimate.add_odometry(31, {1, 0});
  estimate.add_odometry(32, {2, 0});
  EXPECT_FALSE(estimate.remaining_seconds());
  estimate.add_odometry(33, {3, 0});
  EXPECT_EQ(estimate.remaining_seconds(), 77);
  for (int i = 34; i <= 80; ++i) estimate.add_odometry(i, {3, 0});
  EXPECT_EQ(estimate.remaining_seconds(), 77);
  estimate.add_odometry(81, {4, 0});
  EXPECT_EQ(estimate.remaining_seconds(), 76);
  estimate.update_memory(100, 1000);
  EXPECT_EQ(estimate.remaining_seconds(), 0);
}

TEST(MappingCapacity, OdometryWorksWithoutGpuAndSkipsInvalidOrDiscontinuousSamples) {
  MappingCapacity estimate({});
  estimate.add_odometry(1, {0, 0});
  estimate.add_odometry(2, {1, 0});
  estimate.add_odometry(1, {100, 0});
  estimate.add_odometry(3, {0, std::numeric_limits<double>::quiet_NaN()});
  estimate.add_odometry(10, {21, 0});
  estimate.add_odometry(11, {22, 0});
  EXPECT_EQ(estimate.distance(), 2);
  EXPECT_FALSE(estimate.remaining_distance());
  EXPECT_FALSE(estimate.remaining_seconds());
}

}  // namespace
}  // namespace glim
