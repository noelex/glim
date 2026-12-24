#include "loop_search.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <spdlog/spdlog.h>

namespace glim {
namespace {
using namespace loops;

double xy(const Node& a, const Node& b) {
  return (a.pose.translation() - b.pose.translation()).head<2>().norm();
}

struct Match : MissingLoop {
  double score;
  bool precise;
};

std::optional<Match> verify(const LoopSnapshot& map, const Hypothesis& h, const std::vector<Points>& normals, LoopSearch& search) {
  const auto& a = map.nodes[h.target];
  const auto& b = map.nodes[h.source];
  const auto f = align(a, b, normals[h.target], normals[h.source], h.initial, search);
  if (search.cancel || !f.has_geometric_support()) return {};
  Pose reverse = h.initial.inverse();
  reverse.translation() += Eigen::Vector3d(0.05, -0.06, 0.07);
  const auto r = align(b, a, normals[h.source], normals[h.target], reverse, search);
  const double fraction = std::min(f.fraction, r.fraction);
  const double structural = std::min(f.structural_fraction, r.structural_fraction);
  const double rms = std::max(f.rms, r.rms);
  const double condition = std::min(f.conditioning, r.conditioning);
  const Pose cycle = f.transform * r.transform;
  const double distance = cycle.translation().norm();
  const double angle = Eigen::AngleAxisd(cycle.linear()).angle();
  const Pose corrected = a.pose * f.transform;
  const Eigen::Matrix3d rotation = corrected.linear() * b.pose.linear().transpose();
  const Eigen::Vector3d shift = corrected.translation() - b.pose.translation();
  if (shift.head<2>().cwiseAbs().maxCoeff() > 15.5 || std::abs(shift.z()) > 30.5 ||
      std::abs(std::atan2(rotation(1, 0), rotation(0, 0))) > 11.0 * M_PI / 180.0) return {};
  const double tilt = rotation(2, 2);
  if (search.cancel || !r.has_geometric_support() ||
      distance > 0.35 || angle > 0.035 || (f.transform.translation() - h.initial.translation()).norm() > 2.0 ||
      tilt < std::cos(0.08)) return {};
  // In ground-heavy scans require another independently registered pair
  // before treating a small amount of non-ground support as convincing.
  const bool precise = fraction >= 0.15 && rms < 0.075 && distance < 0.10 && angle < 0.010;
  const double score = (structural + fraction) * std::sqrt(condition) / (0.05 + rms + distance);
  const auto kind = precise && structural >= 0.055 ? LoopKind::Manual : LoopKind::Review;
  return Match{{h.target, h.source, kind, f.transform, fraction}, score, precise};
}
}  // namespace

LoopSearch::Progress LoopSearch::progress() const {
  std::lock_guard<std::mutex> lock(progress_mutex);
  return current;
}

void LoopSearch::begin_stage(const char* stage, int first, int last, std::size_t total) {
  std::lock_guard<std::mutex> lock(progress_mutex);
  current = {stage, 0, total, static_cast<double>(first)};
  first_percent = first;
  last_percent = last;
  percent = first;
}

void LoopSearch::advance(std::size_t count) {
  std::lock_guard<std::mutex> lock(progress_mutex);
  if (!current.total) return;
  current.completed += count;
  current.percent = first_percent + (last_percent - first_percent) * (static_cast<double>(current.completed) / current.total);
  percent = static_cast<int>(current.percent);
}

bool same_loop_region(const LoopSnapshot& map, const MissingLoop& a, const MissingLoop& b) {
  if (a.kind == LoopKind::Overlapping && b.kind == LoopKind::Overlapping) {
    const auto intersects = [](SubmapRange x, SubmapRange y) { return x.first <= y.last && y.first <= x.last; };
    return intersects(a.target_range, b.target_range) && intersects(a.source_range, b.source_range);
  }
  const auto near = [&](int i, int j) {
    return (map.nodes[i].pose.translation() - map.nodes[j].pose.translation()).norm() < 22.0;
  };
  return (near(a.target, b.target) && near(a.source, b.source)) ||
         (near(a.target, b.source) && near(a.source, b.target));
}

std::vector<MissingLoop> detect_missing_loops(const LoopSnapshot& map, LoopSearch& search) {
  auto [pairs, overlapping] = proposals(map, search);
  if (search.cancel) return {};
  if (pairs.empty()) {
    search.begin_stage("Done", 100, 100);
    return overlapping;
  }
  std::vector<bool> needed(map.nodes.size());
  for (const auto& h : pairs) needed[h.target] = needed[h.source] = true;
  search.begin_stage("Preparing submaps", 25, 30, std::count(needed.begin(), needed.end(), true));
  std::vector<Points> normals(map.nodes.size());
  std::vector<Projection> projections(map.nodes.size());
  const int threads = std::max(1, search.threads);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int i = 0; i < map.nodes.size(); ++i) {
    if (!needed[i] || search.cancel) continue;
    normals[i] = loops::normals(*map.nodes[i].cloud);
    projections[i] = project(map.nodes[i], normals[i]);
    search.advance();
  }
  if (search.cancel) return {};
  search.begin_stage("Matching candidate pairs", 30, 60, pairs.size());
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int k = 0; k < pairs.size(); ++k) {
    if (search.cancel) continue;
    correlate(map, projections, pairs[k]);
    search.advance();
  }
  if (search.cancel) return {};
  search.begin_stage("Selecting pairs for verification", 60, 60);
  std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
  // Avoid spending the fine registration budget on near-duplicates.
  std::vector<Hypothesis> selected;
  for (const auto& h : pairs) {
    if (h.score < 0.18) break;
    if (search.cancel) return {};
    const auto duplicate = [&](const Hypothesis& x) {
      return xy(map.nodes[h.target], map.nodes[x.target]) < 6 && xy(map.nodes[h.source], map.nodes[x.source]) < 6;
    };
    if (std::count_if(selected.begin(), selected.end(), duplicate) < 2) selected.push_back(h);
  }
  spdlog::info("Loop search: {} uncovered pairs, {} for verification", pairs.size(), selected.size());
  std::vector<std::optional<Match>> matches(selected.size());
  search.begin_stage("Verifying pairs", 60, 99, selected.size());
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int k = 0; k < selected.size(); ++k) {
    if (search.cancel) continue;
    matches[k] = verify(map, selected[k], normals, search);
    search.advance();
  }
  if (search.cancel) return {};
  search.begin_stage("Grouping matches", 99, 99);
  std::vector<Match> sorted;
  for (const auto& match : matches) {
    if (match) sorted.push_back(*match);
  }
  // Compare corrections at a common location. Simply subtracting the
  // translations of the two local transforms would depend on heading.
  for (auto& c : sorted) {
    if (search.cancel) return {};
    const Pose first = map.nodes[c.target].pose * c.target_from_source;
    for (const auto& other : sorted) {
      if (c.target == other.target || c.source == other.source || c.target == other.source || c.source == other.target ||
          !same_loop_region(map, c, other)) continue;
      const Pose transform = map.nodes[other.target].pose * other.target_from_source * map.nodes[other.source].pose.inverse();
      const Pose diff = first.inverse() * transform * map.nodes[c.source].pose;
      if (diff.translation().norm() < 0.5 && Eigen::AngleAxisd(diff.linear()).angle() < 0.035) {
        if (c.precise) c.kind = LoopKind::Manual;
        c.score *= 1.5;
        break;
      }
    }
  }
  std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
    return a.kind == b.kind ? a.score > b.score : a.kind == LoopKind::Manual;
  });
  // Direct Find matches on the same passes were already handled above.
  // For a third visit to the same place, keep a verified manual match
  // to a different pass ahead of a redundant overlap or a review item.
  std::vector<MissingLoop> result;
  const auto append = [&](const MissingLoop& c) {
    if (std::none_of(result.begin(), result.end(), [&](const auto& x) { return same_loop_region(map, c, x); })) result.push_back(c);
  };
  for (const auto& c : sorted) if (c.kind == LoopKind::Manual) append(c);
  for (const auto& c : overlapping) append(c);
  for (const auto& c : sorted) if (c.kind == LoopKind::Review) append(c);
  search.begin_stage("Done", 100, 100);
  return result;
}

}  // namespace glim
