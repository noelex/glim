#include <glim/mapping/loop_detection.hpp>
#include <glim/mapping/temporary_between_factor.hpp>
#include <glim/mapping/async_global_mapping.hpp>
#include <gtsam/inference/Symbol.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam_points/config.hpp>
#include <gtsam_points/factors/integrated_gicp_factor.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#ifdef GTSAM_POINTS_USE_CUDA
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#endif

namespace glim {

std::optional<LoopSnapshot::Edge> submap_registration_edge(const gtsam::NonlinearFactor* factor) {
  if (!factor || factor->keys().size() != 2) return {};
  // Let Find add a registration across a merge. Manual loops still cover their pair.
  if (dynamic_cast<const TemporaryBetweenFactor*>(factor)) return {};
  const gtsam::Symbol a(factor->keys()[0]), b(factor->keys()[1]);
  if (a.chr() != 'x' || b.chr() != 'x') return {};

  // Height and plane constraints can also reference two poses, but leave
  // degrees of freedom that a point cloud registration can constrain.
  gtsam_points::GaussianVoxelMap::ConstPtr level;
  if (const auto* cpu = dynamic_cast<const gtsam_points::IntegratedVGICPFactor*>(factor)) {
    level = cpu->get_target();
#ifdef GTSAM_POINTS_USE_CUDA
  } else if (const auto* gpu = dynamic_cast<const gtsam_points::IntegratedVGICPFactorGPU*>(factor)) {
    level = gpu->get_target();
#endif
  } else if (!dynamic_cast<const gtsam::BetweenFactor<gtsam::Pose3>*>(factor) &&
             !dynamic_cast<const gtsam_points::IntegratedGICPFactor*>(factor)) {
    return {};
  }
  return LoopSnapshot::Edge{static_cast<int>(a.index()), static_cast<int>(b.index()), std::move(level)};
}

std::future<std::shared_ptr<const LoopSnapshot>> AsyncGlobalMapping::loop_snapshot() {
  auto task = std::make_shared<std::packaged_task<std::shared_ptr<const LoopSnapshot>(GlobalMappingBase&)>>(
    [](GlobalMappingBase& map) { return dynamic_cast<GlobalMapping&>(map).loop_snapshot(); });
  auto result = task->get_future();
  graph_requests.push_back([task](GlobalMappingBase& map) { (*task)(map); });
  return result;
}

std::shared_ptr<const LoopSnapshot> GlobalMapping::loop_snapshot() const {
  if (edit_state != GraphEditState::IDLE) return {};
  auto snapshot = std::make_shared<LoopSnapshot>();
  snapshot->max_distance = params.max_implicit_loop_distance;
  snapshot->nodes.resize(submaps.size());
  for (int k = 0; k < registration_sessions.size(); ++k) {
    const auto& range = registration_sessions[k].range;
    for (int i = range.first; i <= range.last; ++i) {
      if (is_pruned(i)) continue;
      const auto& s = *submaps.at(i);
      snapshot->nodes[i] = {k, s.T_world_origin, s.frame, subsampled_submaps.at(i), s.voxelmaps.back()};
    }
  }
  for (const auto& f : isam2->getFactorsUnsafe()) {
    if (auto edge = submap_registration_edge(f.get())) snapshot->edges.push_back(std::move(*edge));
  }
  return snapshot;
}

}  // namespace glim
