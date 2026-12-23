#include "offline_optimizer.hpp"

#include <algorithm>
#include <chrono>
#include <vector>
#include <gtsam_points/optimizers/isam2_ext_impl.hpp>
#include <gtsam_points/optimizers/linearization_hook.hpp>

namespace glim {
namespace {

// Keep the factor slots, linearization point and delta used by the mapping
// callbacks. GaussianFactorGraph::optimize builds a temporary Gaussian Bayes
// tree, so there are no persistent iSAM2 clique separator matrices.
class OfflineOptimizer final : public gtsam_points::ISAM2Ext {
public:
  explicit OfflineOptimizer(const gtsam::ISAM2Params& params) : ISAM2Ext(params) {
    // Removal must clear the corresponding linear slot. A partial check
    // would require a persistent tree to select variables.
    params_.cacheLinearizedFactors = true;
    params_.enablePartialRelinearizationCheck = false;
  }
  using ISAM2Ext::update;

  gtsam_points::ISAM2ResultExt update(
    const gtsam::NonlinearFactorGraph& additions,
    const gtsam::Values& initial,
    const gtsam::ISAM2UpdateParams& options) override {
    const auto start = std::chrono::steady_clock::now();
    gtsam_points::ISAM2ResultExt result;
    result.update_count = ++update_count_;
    result.cliques = 0;
    result.factorsRecalculated = 0;

    // Share iSAM2's factor index and removal bookkeeping, including holes
    // left when the first gravity observation replaces the startup damping.
    const gtsam_points::UpdateImpl step(params_, options);
    addVariables(initial);
    step.pushBackFactors(additions, &nonlinearFactors_, &linearFactors_, &variableIndex_, &result.newFactorsIndices, &result.keysWithRemovedFactors);
    step.computeUnusedKeys(additions, variableIndex_, result.keysWithRemovedFactors, &result.unusedKeys);
    step.gatherInvolvedKeys(additions, nonlinearFactors_, result.keysWithRemovedFactors, &result.markedKeys);
    step.updateKeys(result.markedKeys, &result);
    step.augmentVariableIndex(additions, result.newFactorsIndices, &variableIndex_);
    if (!result.unusedKeys.empty()) removeVariables(result.unusedKeys);

    // Every reused linear factor must still refer to the same theta at
    // *all* of its keys. Only advance the keys selected for relinearization.
    const auto relin = step.gatherRelinearizeKeys(roots_, delta_, fixedVariables_, &result.markedKeys);
    result.variablesRelinearized = result.markedKeys.size();
    if (!relin.empty()) theta_.retractMasked(delta_, relin);
    if (!result.markedKeys.empty()) {
      linearFactors_.resize(nonlinearFactors_.size());
      std::vector<bool> dirty(nonlinearFactors_.size(), options.forceFullSolve);
      if (!options.forceFullSolve) {
        for (const auto i : result.newFactorsIndices) dirty[i] = true;
        if (options.newAffectedKeys) {
          for (const auto& entry : *options.newAffectedKeys) dirty[entry.first] = true;
        }
        for (const auto key : relin) {
          for (const auto i : variableIndex_[key]) dirty[i] = true;
        }
      }
      linearize(dirty, result);
      delta_ = linearFactors_.optimize(params_.getEliminationFunction());
      result.variablesReeliminated = delta_.size();
    }

    result.delta = delta_.norm();
    result.num_factors = nonlinearFactors_.size();
    result.num_values = theta_.size();
    result.elapsed_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
  }

private:
  void linearize(const std::vector<bool>& dirty, gtsam_points::ISAM2ResultExt& result) {
    // Limit CPU and GPU staging buffers to one batch, including on a full
    // pass. Consume each GPU result once even if both endpoints moved.
    constexpr size_t batch_size = 8192;
    gtsam_points::LinearizationHook hook;
    for (size_t begin = 0; begin < dirty.size(); begin += batch_size) {
      const size_t end = std::min(begin + batch_size, dirty.size());
      hook.clear();
      for (size_t i = begin; i < end; ++i) {
        if (dirty[i] && nonlinearFactors_[i]) hook.add(nonlinearFactors_[i]);
      }
      hook.linearize(theta_);
      for (size_t i = begin; i < end; ++i) {
        if (!dirty[i] || !nonlinearFactors_[i]) continue;
        linearFactors_[i] = nonlinearFactors_[i]->linearize(theta_);
        ++result.factorsRecalculated;
      }
    }
    result.gpu_linearization_count = hook.linearization_count();
  }
};

}  // namespace

std::unique_ptr<gtsam_points::ISAM2Ext> make_global_optimizer(const gtsam::ISAM2Params& params, bool offline) {
  // Dogleg uses iSAM2's tree for the trust-region update.
  if (offline && std::holds_alternative<gtsam::ISAM2GaussNewtonParams>(params.optimizationParams)) {
    return std::make_unique<OfflineOptimizer>(params);
  }
  return std::make_unique<gtsam_points::ISAM2Ext>(params);
}

}  // namespace glim
