#include <gtest/gtest.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <glim/mapping/graph_edit.hpp>
#include "offline_optimizer.hpp"

namespace {
using gtsam::symbol_shorthand::X;
using Prior = gtsam::PriorFactor<gtsam::Pose3>;
using Between = gtsam::BetweenFactor<gtsam::Pose3>;
const auto noise = gtsam::noiseModel::Unit::Create(6);

gtsam::Pose3 pose(double x) {
  return gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(x, 0, 0));
}

TEST(OfflineOptimizer, ReusesUnchangedFactorsUntilFullPass) {
  gtsam::ISAM2Params params;
  params.relinearizeSkip = 1;
  params.setRelinearizeThreshold(0.00015);
  auto solver = glim::make_global_optimizer(params, true);
  gtsam::Values initial;
  for (int i = 0; i < 3; ++i) initial.insert(X(i), pose(0));
  gtsam::NonlinearFactorGraph graph;
  graph.emplace_shared<Prior>(X(0), pose(1), noise);
  graph.emplace_shared<Prior>(X(1), pose(2), noise);
  graph.emplace_shared<Between>(X(0), X(1), pose(1), noise);
  graph.emplace_shared<Prior>(X(2), pose(0.00005), noise);
  ASSERT_EQ(solver->update(graph, initial).factorsRecalculated, 4u);
  const auto cached = solver->getLinearFactorsUnsafe();

  const auto incremental = solver->update();
  EXPECT_EQ(incremental.variablesRelinearized, 2u);
  EXPECT_EQ(incremental.variablesReeliminated, 3u);
  EXPECT_EQ(incremental.factorsRecalculated, 3u);
  EXPECT_NE(solver->getLinearFactorsUnsafe()[2], cached[2]);
  EXPECT_EQ(solver->getLinearFactorsUnsafe()[3], cached[3]);
  EXPECT_DOUBLE_EQ(solver->getLinearizationPoint().at<gtsam::Pose3>(X(2)).x(), 0);
  EXPECT_NEAR(solver->calculateEstimate<gtsam::Pose3>(X(2)).x(), 0.00005, 1e-12);
  const auto idle = solver->update();
  EXPECT_EQ(idle.factorsRecalculated, 0u);
  EXPECT_EQ(idle.variablesReeliminated, 0u);

  gtsam::ISAM2UpdateParams full;
  full.force_relinearize = true;
  full.forceFullSolve = true;
  EXPECT_EQ(solver->update({}, {}, full).factorsRecalculated, 4u);
  EXPECT_NE(solver->getLinearFactorsUnsafe()[3], cached[3]);
  EXPECT_NEAR(solver->getLinearizationPoint().at<gtsam::Pose3>(X(2)).x(), 0.00005, 1e-12);
  EXPECT_TRUE(solver->roots().empty());
}

TEST(OfflineOptimizer, RemovalDiscardsLinearFactorAndUnreferencedVariable) {
  auto solver = glim::make_global_optimizer({}, true);
  gtsam::Values initial;
  initial.insert(X(0), pose(0));
  initial.insert(X(1), pose(1));
  gtsam::NonlinearFactorGraph graph;
  graph.emplace_shared<Prior>(X(0), pose(0), noise);
  graph.emplace_shared<Between>(X(0), X(1), pose(1), noise);
  solver->update(graph, initial);
  gtsam::NonlinearFactorGraph additions;
  additions.emplace_shared<Prior>(X(0), pose(2), noise);
  const auto added = solver->update(additions);
  EXPECT_EQ(added.factorsRecalculated, 1u);
  EXPECT_NEAR(solver->calculateEstimate<gtsam::Pose3>(X(1)).x(), 2, 1e-10);
  solver->update();
  solver->update({}, {}, added.newFactorsIndices);
  EXPECT_NEAR(solver->calculateEstimate<gtsam::Pose3>(X(1)).x(), 1, 1e-10);
  EXPECT_FALSE(solver->getLinearFactorsUnsafe()[2]);
  solver->update({}, {}, gtsam::FactorIndices{1});
  EXPECT_FALSE(solver->valueExists(X(1)));
  EXPECT_NEAR(solver->calculateEstimate<gtsam::Pose3>(X(0)).x(), 0, 1e-10);
}

TEST(OfflineOptimizer, TrialKeepsBayesTreeOnlyForOnlineAndDogleg) {
  gtsam::Values initial;
  initial.insert(X(0), pose(0));
  initial.insert(X(1), pose(0));
  gtsam::NonlinearFactorGraph graph;
  graph.emplace_shared<Prior>(X(0), pose(0), noise);
  graph.emplace_shared<Between>(X(0), X(1), pose(1), noise);
  const auto online = glim::build_trial_isam2(graph, initial, {});
  const auto offline = glim::build_trial_isam2(graph, initial, {}, true);
  EXPECT_FALSE(online.optimizer->roots().empty());
  EXPECT_TRUE(offline.optimizer->roots().empty());
  EXPECT_TRUE(online.estimate.equals(offline.estimate, 1e-10));
  gtsam::ISAM2Params dogleg;
  dogleg.setOptimizationParams(gtsam::ISAM2DoglegParams());
  const auto trial = glim::build_trial_isam2(graph, initial, dogleg, true);
  EXPECT_FALSE(trial.optimizer->roots().empty());
}
}  // namespace
