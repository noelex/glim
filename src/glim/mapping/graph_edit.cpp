#include <glim/mapping/graph_edit.hpp>
#include <glim/mapping/pose3_gauge_factor.hpp>
#include <glim/mapping/temporary_between_factor.hpp>
#include "offline_optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>

#include <gtsam_points/factors/linear_damping_factor.hpp>

namespace glim {
namespace {

bool is_pose_key(const gtsam::Key key) {
  return gtsam::Symbol(key).chr() == 'x';
}

// A previously merged map can contain several gravity weights. Prefer the
// joining submap, then the closest surviving observation in submap order.
std::optional<double> gravity_sigma_near(
  const gtsam::NonlinearFactorGraph& factors,
  gtsam::Key endpoint,
  const std::vector<RegistrationSession>& sessions) {
  const auto* session = sessions.empty() ? nullptr : &registration_session_for(sessions, gtsam::Symbol(endpoint).index());
  std::optional<double> sigma;
  gtsam::Key closest = 0;
  const auto distance = [endpoint](gtsam::Key key) { return key > endpoint ? key - endpoint : endpoint - key; };
  for (const auto& factor : factors) {
    const auto gravity = dynamic_cast<const gtsam::Pose3AttitudeFactor*>(factor.get());
    if (!gravity || !is_pose_key(gravity->key()) || !gravity->nRef().unitVector().isApprox(-gtsam::Vector3::UnitZ())) {
      continue;
    }
    const auto noise = dynamic_cast<const gtsam::noiseModel::Isotropic*>(gravity->noiseModel().get());
    if (!noise || !std::isfinite(noise->sigma()) || noise->sigma() <= 0.0) {
      continue;
    }
    const auto key = gravity->key();
    const int id = gtsam::Symbol(key).index();
    if (session && (id < session->range.first || id > session->range.last)) {
      continue;
    }
    if (!sigma || distance(key) < distance(closest) || (distance(key) == distance(closest) && key < closest)) {
      sigma = noise->sigma();
      closest = key;
    }
  }
  return sigma;
}

gtsam::SharedNoiseModel adjust_merge_tilt(
  const gtsam::Pose3& world_pose2,
  const gtsam::noiseModel::Gaussian& noise,
  double target_sigma,
  double source_sigma) {
  // BetweenFactor expresses its rotation error in key2's local tangent frame.
  // Project world Z into that frame after alignment, including for reversed edges.
  const gtsam::Vector3 up = world_pose2.rotation().unrotate(gtsam::Vector3::UnitZ()).normalized();
  gtsam::Matrix6 keep = gtsam::Matrix6::Identity();
  keep.topLeftCorner<3, 3>() = up * up.transpose();
  const double tilt_variance = 2.0 * (target_sigma * target_sigma + source_sigma * source_sigma);
  const gtsam::Matrix6 covariance = keep * noise.covariance() * keep.transpose() + tilt_variance * (gtsam::Matrix6::Identity() - keep);
  return gtsam::noiseModel::Gaussian::Covariance(covariance, false);
}

class KeyComponents {
public:
  explicit KeyComponents(const gtsam::Values& values) {
    for (const auto& value : values) {
      parents[value.key] = value.key;
    }
  }

  gtsam::Key find(const gtsam::Key key) {
    auto& parent = parents.at(key);
    if (parent != key) {
      parent = find(parent);
    }
    return parent;
  }

  void connect(const gtsam::Key first, const gtsam::Key second) {
    const auto first_root = find(first);
    const auto second_root = find(second);
    if (first_root == second_root) {
      return;
    }

    // Always keep the smaller root so component output is deterministic.
    if (first_root < second_root) {
      parents[second_root] = first_root;
    } else {
      parents[first_root] = second_root;
    }
  }

private:
  std::map<gtsam::Key, gtsam::Key> parents;
};

}  // namespace

gtsam::KeyVector SubmapStateKeys::all() const {
  return {origin_pose, endpoint_poses[0], endpoint_poses[1], velocities[0], velocities[1], biases[0], biases[1]};
}

SubmapStateKeys submap_state_keys(const int submap_id) {
  if (submap_id < 0) {
    throw std::invalid_argument("submap ID must be nonnegative");
  }

  using gtsam::symbol_shorthand::B;
  using gtsam::symbol_shorthand::E;
  using gtsam::symbol_shorthand::V;
  using gtsam::symbol_shorthand::X;
  return {X(submap_id), {E(2 * submap_id), E(2 * submap_id + 1)}, {V(2 * submap_id), V(2 * submap_id + 1)}, {B(2 * submap_id), B(2 * submap_id + 1)}};
}

gtsam::KeySet collect_submap_state_keys(const std::vector<int>& submap_ids) {
  gtsam::KeySet keys;
  for (const int submap_id : submap_ids) {
    const auto state_keys = submap_state_keys(submap_id).all();
    keys.insert(state_keys.begin(), state_keys.end());
  }
  return keys;
}

gtsam::Values filter_values_by_keys(const gtsam::Values& values, const gtsam::KeySet& removed_keys) {
  gtsam::Values filtered;
  for (const auto& value : values) {
    if (!removed_keys.count(value.key)) {
      filtered.insert(value.key, value.value);
    }
  }
  return filtered;
}

gtsam::NonlinearFactorGraph filter_factors_by_keys(const gtsam::NonlinearFactorGraph& factors, const gtsam::KeySet& removed_keys) {
  gtsam::NonlinearFactorGraph filtered;
  for (const auto& factor : factors) {
    if (!factor) {
      continue;
    }

    // Inspect keys instead of factor types so future multi-key factors are
    // pruned without adding factor-specific cases here.
    const bool touches_removed_key = std::any_of(factor->keys().begin(), factor->keys().end(), [&](const gtsam::Key key) { return removed_keys.count(key) != 0; });
    if (!touches_removed_key) {
      filtered.push_back(factor);
    }
  }
  return filtered;
}

void validate_factor_keys(const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values) {
  for (size_t i = 0; i < factors.size(); i++) {
    const auto& factor = factors[i];
    if (!factor) {
      throw std::invalid_argument("factor " + std::to_string(i) + " is null");
    }
    for (const gtsam::Key key : factor->keys()) {
      if (!values.exists(key)) {
        throw std::invalid_argument("factor " + std::to_string(i) + " references missing key " + gtsam::DefaultKeyFormatter(key));
      }
    }
  }
}

std::vector<PoseGaugeAnchor> find_pose_gauge_anchors(const gtsam::NonlinearFactorGraph& factors) {
  std::vector<PoseGaugeAnchor> anchors;
  for (const auto& factor : factors) {
    if (!factor) {
      continue;
    }

    const auto prior = dynamic_cast<const gtsam::PriorFactor<gtsam::Pose3>*>(factor.get());
    if (prior && is_pose_key(prior->key())) {
      anchors.push_back({PoseGaugeAnchor::Type::POSE_PRIOR, prior->key(), prior->prior(), prior->noiseModel(), {}});
      continue;
    }

    const auto gauge = dynamic_cast<const Pose3GaugeFactor*>(factor.get());
    if (gauge && is_pose_key(gauge->key())) {
      anchors.push_back({PoseGaugeAnchor::Type::POSITION_HEADING, gauge->key(), {}, gauge->noiseModel(), {}});
      continue;
    }

    const auto damping = dynamic_cast<const gtsam_points::LinearDampingFactor*>(factor.get());
    if (damping && damping->keys().size() == 1 && is_pose_key(damping->keys().front())) {
      // LinearContainerFactor::dim() is always one for Hessian-backed factors,
      // so identify a full pose gauge anchor from the information matrix instead.
      const auto information = damping->toHessian()->information();
      if (information.rows() == 6 && information.cols() == 6) {
        const auto diagonal = information.diagonal();
        if ((diagonal.array() > 0.0).all()) {
          anchors.push_back({PoseGaugeAnchor::Type::LINEAR_DAMPING, damping->keys().front(), {}, nullptr, diagonal});
        }
      }
    }
  }
  return anchors;
}

gtsam::Key select_pose_gauge_anchor_key(const std::vector<PoseGaugeAnchor>& anchors) {
  if (anchors.empty()) {
    throw std::invalid_argument("no pose gauge anchor found");
  }

  return std::min_element(anchors.begin(), anchors.end(), [](const auto& lhs, const auto& rhs) { return gtsam::Symbol(lhs.key).index() < gtsam::Symbol(rhs.key).index(); })->key;
}

void ensure_pose_gauge_anchor(
  gtsam::NonlinearFactorGraph& candidate_factors,
  const gtsam::Values& candidate_values,
  const std::vector<PoseGaugeAnchor>& original_anchors,
  const std::vector<int>& active_target_submaps) {
  const auto primary_key = select_pose_gauge_anchor_key(original_anchors);
  const bool has_gravity = std::any_of(candidate_factors.begin(), candidate_factors.end(), [](const auto& factor) {
    const auto attitude = dynamic_cast<const gtsam::Pose3AttitudeFactor*>(factor.get());
    return attitude && is_pose_key(attitude->key());
  });
  // Pruning can remove the last tilt observation even if a previously transferred anchor survives.
  if (!has_gravity) {
    for (auto& factor : candidate_factors) {
      const auto gauge = dynamic_cast<const Pose3GaugeFactor*>(factor.get());
      if (gauge && gauge->key() == primary_key) {
        const double sigma = gauge->noiseModel()->sigmas()[0];
        factor = gtsam::make_shared<gtsam_points::LinearDampingFactor>(primary_key, 6, 1.0 / (sigma * sigma));
      }
    }
  }
  const auto candidate_anchors = find_pose_gauge_anchors(candidate_factors);
  const bool primary_anchor_exists = std::any_of(candidate_anchors.begin(), candidate_anchors.end(), [primary_key](const auto& anchor) { return anchor.key == primary_key; });
  if (primary_anchor_exists) {
    return;
  }
  if (candidate_values.exists(primary_key)) {
    throw std::invalid_argument("primary pose gauge anchor is missing while its value remains active");
  }
  if (active_target_submaps.empty()) {
    throw std::invalid_argument("cannot transfer pose gauge anchor without an active target submap");
  }

  for (const int submap_id : active_target_submaps) {
    if (!candidate_values.exists(submap_state_keys(submap_id).origin_pose)) {
      throw std::invalid_argument("active target submap is missing its pose value");
    }
  }

  const int target_id = *std::min_element(active_target_submaps.begin(), active_target_submaps.end());
  const auto target_key = submap_state_keys(target_id).origin_pose;
  for (const auto& anchor : original_anchors) {
    if (anchor.key != primary_key) {
      continue;
    }

    if (anchor.type == PoseGaugeAnchor::Type::POSE_PRIOR) {
      // GlobalMapping treats Pose3 priors as gauge constraints, so preserve
      // their strength while anchoring the new pose at its current estimate.
      candidate_factors.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(target_key, candidate_values.at<gtsam::Pose3>(target_key), anchor.noise_model);
    } else if (anchor.type == PoseGaugeAnchor::Type::POSITION_HEADING) {
      if (has_gravity) {
        candidate_factors.emplace_shared<Pose3GaugeFactor>(target_key, candidate_values.at<gtsam::Pose3>(target_key), anchor.noise_model);
      } else {
        const double sigma = anchor.noise_model->sigmas()[0];
        candidate_factors.emplace_shared<gtsam_points::LinearDampingFactor>(target_key, 6, 1.0 / (sigma * sigma));
      }
    } else {
      candidate_factors.emplace_shared<gtsam_points::LinearDampingFactor>(target_key, anchor.damping_diagonal);
    }
  }
}

GraphConnectivity analyze_graph_connectivity(const gtsam::Values& values, const gtsam::NonlinearFactorGraph& factors, const gtsam::Key anchor_key) {
  validate_factor_keys(factors, values);
  if (!values.exists(anchor_key)) {
    throw std::invalid_argument("pose gauge anchor key is missing from values");
  }

  KeyComponents key_components(values);
  for (const auto& factor : factors) {
    const auto& keys = factor->keys();
    // A factor is a hyperedge: joining every key to the first key connects the
    // whole hyperedge without reducing it to submap-owner X-X edges.
    for (size_t i = 1; i < keys.size(); i++) {
      key_components.connect(keys.front(), keys[i]);
    }
  }

  std::map<gtsam::Key, gtsam::KeyVector> components_by_root;
  for (const auto& value : values) {
    components_by_root[key_components.find(value.key)].push_back(value.key);
  }

  GraphConnectivity connectivity;
  for (auto& item : components_by_root) {
    connectivity.components.push_back(std::move(item.second));
  }

  const auto anchor_root = key_components.find(anchor_key);
  std::set<gtsam::Key> pose_roots;
  for (const auto& value : values) {
    const auto root = key_components.find(value.key);
    if (root == anchor_root) {
      connectivity.reachable_keys.push_back(value.key);
    }
    if (is_pose_key(value.key)) {
      pose_roots.insert(root);
      if (root != anchor_root) {
        connectivity.unreachable_pose_keys.push_back(value.key);
      }
    }
  }
  connectivity.pose_component_count = pose_roots.size();

  return connectivity;
}

gtsam::Values transform_session_values(const gtsam::Values& values, const gtsam::Pose3& transform) {
  gtsam::Values transformed;
  for (const auto& value : values) {
    const gtsam::Symbol symbol(value.key);
    if (symbol.chr() == 'x' || symbol.chr() == 'e') {
      transformed.insert(value.key, transform * value.value.cast<gtsam::Pose3>());
    } else if (symbol.chr() == 'v') {
      transformed.insert(value.key, transform.rotation().rotate(value.value.cast<gtsam::Vector3>()));
    } else {
      transformed.insert(value.key, value.value);
    }
  }
  return transformed;
}

namespace {

// Split the selection by active pose ownership. Archived IDs may occur inside
// a range and must not be counted or reintroduced into either graph.
struct PruningPlan {
  gtsam::KeySet removed;
  std::vector<int> retained_target;
};

PruningPlan filter_target(
  CandidateGraph& candidate,
  const gtsam::NonlinearFactorGraph& target_factors,
  const gtsam::Values& target_values,
  const std::vector<SubmapRange>& ranges,
  int total_submaps,
  int target_count,
  const gtsam::Values* source_values = nullptr) {
  candidate.requested_prune_ranges = normalize_submap_ranges(ranges);
  const auto selected = submap_ranges_to_mask(candidate.requested_prune_ranges, total_submaps);
  PruningPlan plan;
  std::vector<int> pruned_ids;
  bool retained_source = false;
  for (int id = 0; id < total_submaps; ++id) {
    const auto& values = source_values && id >= target_count ? *source_values : target_values;
    if (!values.exists(gtsam::Symbol('x', id))) continue;
    if (selected[id]) {
      pruned_ids.push_back(id);
    } else if (id < target_count) {
      plan.retained_target.push_back(id);
    } else {
      retained_source = true;
    }
  }
  if (plan.retained_target.empty()) {
    throw std::invalid_argument("Current map must retain at least one active submap.");
  }
  if (source_values && !retained_source) {
    throw std::invalid_argument("Incoming map must retain at least one active submap.");
  }

  candidate.applied_prune_ranges = submap_ids_to_ranges(pruned_ids);
  plan.removed = collect_submap_state_keys(pruned_ids);
  candidate.factors = filter_factors_by_keys(target_factors, plan.removed);
  candidate.values = filter_values_by_keys(target_values, plan.removed);
  return plan;
}

void refresh_connectivity(CandidateGraph& candidate) {
  const auto anchor_key = select_pose_gauge_anchor_key(find_pose_gauge_anchors(candidate.factors));
  candidate.connectivity = analyze_graph_connectivity(candidate.values, candidate.factors, anchor_key);
  if (candidate.connectivity.all_poses_reachable()) {
    candidate.diagnostic.clear();
  } else {
    candidate.diagnostic = "Graph has " + std::to_string(candidate.connectivity.orphaned_subgraph_count()) +
                           " orphaned subgraph(s). Add loop closures or find overlapping submaps to connect the graph.";
  }
}

}  // namespace

CandidateGraph build_pruning_candidate(
  const gtsam::NonlinearFactorGraph& factors,
  const gtsam::Values& values,
  int total_submaps,
  const std::vector<SubmapRange>& ranges) {
  CandidateGraph candidate;
  const auto plan = filter_target(candidate, factors, values, ranges, total_submaps, total_submaps);
  if (candidate.applied_prune_ranges.empty()) {
    throw std::invalid_argument("Select at least one active submap to prune.");
  }
  ensure_pose_gauge_anchor(candidate.factors, candidate.values, find_pose_gauge_anchors(factors), plan.retained_target);
  refresh_connectivity(candidate);
  return candidate;
}

CandidateGraph build_session_merge_candidate(
  const gtsam::NonlinearFactorGraph& target_factors,
  const gtsam::Values& target_values,
  const gtsam::NonlinearFactorGraph& source_factors,
  const gtsam::Values& source_values,
  const int source_begin,
  const int total_submaps,
  const SessionMergeOptions& options,
  const std::vector<RegistrationSession>& sessions) {
  if (source_begin <= 0 || source_begin >= total_submaps) {
    throw std::invalid_argument("session merge candidate requires non-empty target and source sessions");
  }
  if (!options.merge_factor) {
    throw std::invalid_argument("session merge candidate requires a merge factor");
  }

  validate_factor_keys(target_factors, target_values);
  validate_factor_keys(source_factors, source_values);
  const auto original_anchors = find_pose_gauge_anchors(target_factors);

  CandidateGraph candidate;
  const auto plan = filter_target(candidate, target_factors, target_values, options.prune_ranges, total_submaps, source_begin, &source_values);
  const auto& pruned_keys = plan.removed;

  const auto merge_factor = dynamic_cast<const gtsam::BetweenFactor<gtsam::Pose3>*>(options.merge_factor.get());
  if (!merge_factor) {
    throw std::invalid_argument("merge factor must be BetweenFactor<Pose3>");
  }
  const gtsam::Symbol first_symbol(merge_factor->key1());
  const gtsam::Symbol second_symbol(merge_factor->key2());
  if (first_symbol.chr() != 'x' || second_symbol.chr() != 'x') {
    throw std::invalid_argument("merge factor must connect two submap poses");
  }

  const bool first_is_target = first_symbol.index() < static_cast<size_t>(source_begin);
  const bool second_is_target = second_symbol.index() < static_cast<size_t>(source_begin);
  if (first_is_target == second_is_target) {
    throw std::invalid_argument("merge factor must connect target and source sessions");
  }

  const gtsam::Key target_key = first_is_target ? merge_factor->key1() : merge_factor->key2();
  const gtsam::Key source_key = first_is_target ? merge_factor->key2() : merge_factor->key1();
  if (gtsam::Symbol(source_key).index() >= static_cast<size_t>(total_submaps)) {
    throw std::invalid_argument("merge factor source is outside the pending source session");
  }
  if (pruned_keys.count(target_key) || pruned_keys.count(source_key)) {
    throw std::invalid_argument("merge factor references a pruned submap");
  }
  if (!target_values.exists(target_key) || !source_values.exists(source_key)) {
    throw std::invalid_argument("merge factor references a missing pose value");
  }

  const gtsam::Pose3 target_pose = target_values.at<gtsam::Pose3>(target_key);
  const gtsam::Pose3 source_pose = source_values.at<gtsam::Pose3>(source_key);
  const gtsam::Pose3 target_T_source = first_is_target ? merge_factor->measured() : merge_factor->measured().inverse();
  const gtsam::Pose3 world_target_T_world_source = target_pose * target_T_source * source_pose.inverse();
  const auto filtered_source_values = filter_values_by_keys(source_values, pruned_keys);
  const auto transformed_source_values = transform_session_values(filtered_source_values, world_target_T_world_source);

  const auto filtered_source_factors = filter_factors_by_keys(source_factors, pruned_keys);
  const auto target_sigma = gravity_sigma_near(candidate.factors, target_key, sessions);
  const auto source_sigma = gravity_sigma_near(filtered_source_factors, source_key, sessions);
  candidate.factors.add(filtered_source_factors);
  candidate.values.insert(transformed_source_values);
  auto merge_noise = merge_factor->noiseModel();
  const auto noise = dynamic_cast<const gtsam::noiseModel::Gaussian*>(merge_noise.get());
  if (target_sigma && source_sigma && noise && !noise->isConstrained()) {
    const auto& world_pose2 = candidate.values.at<gtsam::Pose3>(merge_factor->key2());
    merge_noise = adjust_merge_tilt(world_pose2, *noise, *target_sigma, *source_sigma);
  }
  candidate.factors.emplace_shared<TemporaryBetweenFactor>(merge_factor->key1(), merge_factor->key2(), merge_factor->measured(), merge_noise);

  ensure_pose_gauge_anchor(candidate.factors, candidate.values, original_anchors, plan.retained_target);
  refresh_connectivity(candidate);
  return candidate;
}

void append_candidate_factors(CandidateGraph& candidate, const gtsam::NonlinearFactorGraph& factors) {
  validate_factor_keys(factors, candidate.values);
  candidate.factors.add(factors);
  refresh_connectivity(candidate);
}

TrialISAM2Build build_trial_isam2(const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values, const gtsam::ISAM2Params& params) {
  return build_trial_isam2(factors, values, params, false);
}

TrialISAM2Build build_trial_isam2(const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values, const gtsam::ISAM2Params& params, bool offline) {
  validate_factor_keys(factors, values);

  // iSAM2 can retain an unreferenced initial value without proving it is
  // observable, so reject such values before accepting the trial build.
  gtsam::KeySet referenced_keys;
  for (const auto& factor : factors) {
    referenced_keys.insert(factor->keys().begin(), factor->keys().end());
  }
  for (const auto& value : values) {
    if (!referenced_keys.count(value.key)) {
      throw std::invalid_argument("candidate value is not referenced by any factor: " + gtsam::DefaultKeyFormatter(value.key));
    }
  }

  const auto anchor_key = select_pose_gauge_anchor_key(find_pose_gauge_anchors(factors));
  const auto connectivity = analyze_graph_connectivity(values, factors, anchor_key);
  if (!connectivity.all_poses_reachable()) {
    throw std::invalid_argument("not all pose values are reachable from the pose gauge anchor");
  }

  TrialISAM2Build result;
  result.optimizer = make_global_optimizer(params, offline);
  result.update_result = result.optimizer->update(factors, values);
  result.estimate = result.optimizer->calculateEstimate();

  if (result.estimate.size() != values.size()) {
    throw std::runtime_error("trial iSAM2 result does not contain all candidate values");
  }
  for (const auto& value : values) {
    if (!result.estimate.exists(value.key)) {
      throw std::runtime_error("trial iSAM2 result is missing key " + gtsam::DefaultKeyFormatter(value.key));
    }
  }

  return result;
}

}  // namespace glim
