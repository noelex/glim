#include "loop_search.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <tuple>
#include <gtsam_points/config.hpp>
#ifdef GTSAM_POINTS_USE_CUDA
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>
#endif

namespace glim::loops {
namespace {
using Pair = std::pair<int, int>;
constexpr double coverage_distance = 30.0;
constexpr double registration_radius = 45.0;
constexpr double registration_neighbourhood = 6.0;
// Bound the work between cancellation checks and progress updates.
constexpr std::size_t batch_size = 256;

struct OverlapCheck {
  int target, source;
  gtsam_points::GaussianVoxelMap::ConstPtr voxels;
  double overlap = 1.0;  // Relative poses and GICP do not need a voxel test.
};

// Keep the original pair order even when only some checks can run on the GPU.
template <class Check>
void measure(const LoopSnapshot& map, std::vector<Check>& checks, const LoopSearch& search) {
#ifdef GTSAM_POINTS_USE_CUDA
  std::vector<gtsam_points::GaussianVoxelMap::ConstPtr> targets;
  std::vector<gtsam_points::PointCloud::ConstPtr> sources;
  std::vector<Pose> deltas;
  std::vector<std::size_t> indices;
#endif
  for (std::size_t k = 0; k < checks.size(); ++k) {
    if (search.cancel) return;
    auto& check = checks[k];
    if (!check.voxels) continue;
    const auto& b = map.nodes[check.source];
    const Pose delta = map.nodes[check.target].pose.inverse() * b.pose;
#ifdef GTSAM_POINTS_USE_CUDA
    if (b.sampled->points_gpu && dynamic_cast<const gtsam_points::GaussianVoxelMapGPU*>(check.voxels.get())) {
      targets.push_back(check.voxels);
      sources.push_back(b.sampled);
      deltas.push_back(delta);
      indices.push_back(k);
      continue;
    }
#endif
    check.overlap = gtsam_points::overlap_auto(check.voxels, b.sampled, delta);
  }
#ifdef GTSAM_POINTS_USE_CUDA
  if (indices.empty() || search.cancel) return;
  const auto overlaps = gtsam_points::overlap_gpu(targets, sources, deltas);
  for (std::size_t k = 0; k < indices.size(); ++k) checks[indices[k]].overlap = overlaps[k];
#endif
}

// Measure coverage independently along each pass. Two crossings at the
// same position can be far apart on the trajectory, even in one recording.
struct Tracks {
  explicit Tracks(const LoopSnapshot& map) : nodes(map.nodes), path(nodes.size()), sample(nodes.size()) {
    int previous = -1;
    int last_sample = -1;
    for (int i = 0; i < nodes.size(); ++i) {
      if (!valid(i)) continue;
      if (previous >= 0 && nodes[previous].recording == nodes[i].recording) {
        path[i] = path[previous] + (nodes[i].pose.translation() - nodes[previous].pose.translation()).norm();
      }
      if (!continuous(i - 1, i)) last_sample = -1;
      // Only the expensive drift search is thinned. Find examines every submap.
      if (last_sample < 0 || path[i] - path[last_sample] >= 2.0 || !continuous(i, i + 1)) {
        sample[i] = true;
        last_sample = i;
      }
      previous = i;
    }
  }

  SubmapRange window(int i, double distance) const {
    int first = i, last = i;
    while (continuous(first - 1, first) && path[i] - path[first - 1] <= distance) --first;
    while (continuous(last, last + 1) && path[last + 1] - path[i] <= distance) ++last;
    return {first, last};
  }

  bool valid(int i) const {
    return i >= 0 && i < nodes.size() && nodes[i].cloud && nodes[i].cloud->size();
  }

  bool continuous(int i, int j) const {
    return valid(i) && valid(j) && nodes[i].recording == nodes[j].recording;
  }

  bool revisit(int i, int j) const {
    if (nodes[i].recording != nodes[j].recording) return true;
    const double xy = (nodes[i].pose.translation() - nodes[j].pose.translation()).head<2>().norm();
    return path[j] - path[i] >= std::max(25.0, 1.5 * xy);
  }

  const std::vector<Node>& nodes;
  std::vector<double> path;
  std::vector<bool> sample;
};

// For a voxel hit, a source point must fall within one voxel width of
// some target point on every target-local axis. If the source origin is
// too far from that box, even its farthest min_overlap fraction cannot
// produce enough hits. This avoids distant GPU queries on dense maps.
struct OverlapBounds {
  Eigen::AlignedBox3d box;
  double radius_squared = 0;

  void build(const Node& node, double threshold) {
    for (size_t i = 0; i < node.cloud->size(); ++i) box.extend(node.cloud->points[i].head<3>());
    const double margin = node.coarse->voxel_resolution() + 0.001;  // Allow float rounding on the GPU.
    box.min().array() -= margin;
    box.max().array() += margin;

    std::vector<double> radii(node.sampled->size());
    if (radii.empty()) return;
    for (size_t i = 0; i < radii.size(); ++i) radii[i] = node.sampled->points[i].head<3>().squaredNorm();
    // Round conservatively so a pair exactly on the threshold still reaches Find's test.
    const auto rank = static_cast<size_t>((radii.size() - 1) * std::clamp(threshold, 0.0, 1.0));
    std::nth_element(radii.begin(), radii.begin() + rank, radii.end(), std::greater<double>{});
    radius_squared = radii[rank];
  }
};

// For each target, store the union of source intervals already connected
// to its neighbourhood. Ordinary along-track odometry must not cover a loop.
class Coverage {
public:
  explicit Coverage(const Tracks& tracks) : tracks(tracks), ranges(tracks.nodes.size()) {}

  void add(int target, int source, double distance) {
    const auto span = tracks.window(target, distance);
    const auto other = tracks.window(source, distance);
    for (int i = span.first; i <= span.last; ++i) {
      auto& row = ranges[i];
      if (row.empty() || other.first > row.back().last + 1 || row.back().first > other.last + 1) {
        row.push_back(other);
      } else {
        row.back().first = std::min(row.back().first, other.first);
        row.back().last = std::max(row.back().last, other.last);
      }
    }
  }

  void merge() {
    for (auto& row : ranges) row = normalize_submap_ranges(row);
  }

  bool contains(int target, int source) const {
    const auto& row = ranges[target];
    const auto it = std::lower_bound(row.begin(), row.end(), source, [](const auto& span, int id) { return span.last < id; });
    return it != row.end() && it->first <= source;
  }

private:
  const Tracks& tracks;
  std::vector<std::vector<SubmapRange>> ranges;
};

// Repeated bays can register well even in both directions. Skip the drift
// search if two distinct submaps already tie the visits together.
bool share_two_neighbours(const std::set<int>& a, const std::set<int>& b) {
  if (a.size() < 2 || b.size() < 2) return false;
  int count = 0;
  for (int id : a) {
    if (b.count(id) && ++count == 2) return true;
  }
  return false;
}

struct Region {
  MissingLoop loop;
  double best_overlap;
};

void add_region(const Tracks& tracks, std::vector<Region>& regions, int i, int j, double overlap) {
  const auto target = tracks.window(i, coverage_distance);
  const auto source = tracks.window(j, coverage_distance);
  const auto near = [](const SubmapRange& a, const SubmapRange& b) {
    return a.first <= b.last && a.last >= b.first;
  };
  const auto extend = [](SubmapRange& span, const SubmapRange& other) {
    span.first = std::min(span.first, other.first);
    span.last = std::max(span.last, other.last);
  };

  Region current{{i, j, LoopKind::Overlapping}, overlap};
  // A new match can bridge two previously disjoint stretches.
  for (auto it = regions.begin(); it != regions.end();) {
    const auto& other = it->loop;
    if (!near(target, other.target_range) || !near(source, other.source_range)) {
      ++it;
      continue;
    }
    if (it->best_overlap > current.best_overlap) {
      current.best_overlap = it->best_overlap;
      current.loop.target = other.target;
      current.loop.source = other.source;
    }
    extend(current.loop.target_range, other.target_range);
    extend(current.loop.source_range, other.source_range);
    current.loop.pair_count += other.pair_count;
    it = regions.erase(it);
  }
  regions.push_back(current);
}
}  // namespace

Proposals proposals(const LoopSnapshot& map, LoopSearch& search) {
  Tracks tracks(map);
  Coverage connected(tracks);
  // A neighbour can make another Find suggestion redundant while the
  // point clouds farther along the same pass still need manual alignment.
  Coverage skip_registration(tracks);
  std::map<Pair, bool> existing;
  std::vector<std::set<int>> loop_neighbours(map.nodes.size());
  search.begin_stage("Checking existing constraints", 0, 10, map.edges.size());
  std::vector<OverlapCheck> checks, coarse_checks;
  for (std::size_t first = 0; first < map.edges.size(); first += batch_size) {
    if (search.cancel) return {};
    const auto last = std::min(first + batch_size, map.edges.size());
    checks.clear();
    for (std::size_t k = first; k < last; ++k) {
      const auto& edge = map.edges[k];
      const auto [i, j] = std::minmax(edge.target, edge.source);
      if (!tracks.valid(i) || !tracks.valid(j) || !tracks.revisit(i, j) || loop_neighbours[i].count(j)) continue;
      checks.push_back({edge.target, edge.source, edge.voxels});
    }
    measure(map, checks, search);
    if (search.cancel) return {};
    coarse_checks.clear();
    for (const auto& check : checks) {
      const auto [i, j] = std::minmax(check.target, check.source);
      // A pair with zero inliers on every directed level still blocks Find.
      auto& active = existing[{i, j}];
      if (!(check.overlap > 0.0)) continue;
      if (!active) {
        active = true;
        connected.add(i, j, coverage_distance);
        skip_registration.add(i, j, registration_neighbourhood);
      }
      if (loop_neighbours[i].count(j)) continue;
      // Refined levels need some support themselves, but can use Find's
      // coarser level to reach the overlap threshold for indirect coverage.
      if (check.voxels) {
        const auto count = map.nodes[check.source].sampled->size();
        if (std::lround(check.overlap * count) < min_registration_inliers) continue;
        if (check.overlap < search.min_overlap) {
          const auto& coarse = map.nodes[check.target].coarse;
          if (check.voxels != coarse) coarse_checks.push_back({check.target, check.source, coarse});
          continue;
        }
      }
      loop_neighbours[i].insert(j);
      loop_neighbours[j].insert(i);
    }
    measure(map, coarse_checks, search);
    if (search.cancel) return {};
    for (const auto& check : coarse_checks) {
      if (check.overlap < search.min_overlap) continue;
      loop_neighbours[check.target].insert(check.source);
      loop_neighbours[check.source].insert(check.target);
    }
    search.advance(last - first);
  }
  connected.merge();

  search.begin_stage("Scanning submaps", 10, 25, map.nodes.size());
  const double radius = std::max(registration_radius, map.max_distance);
  std::map<Pair, std::vector<int>> cells;
  std::vector<OverlapBounds> bounds(map.nodes.size());
  std::vector<Region> regions;
  std::vector<Hypothesis> manual;
  struct Candidate : OverlapCheck {
    bool covered, sampled;
  };
  std::vector<Candidate> candidates;
  const auto process_candidates = [&] {
    measure(map, candidates, search);
    if (search.cancel) return;
    for (const auto& c : candidates) {
      const int i = c.target, j = c.source;
      if (c.voxels && c.overlap >= search.min_overlap) {
        if (!c.covered) add_region(tracks, regions, i, j, c.overlap);
        skip_registration.add(i, j, c.covered ? registration_neighbourhood : coverage_distance);
      } else if (c.sampled && !share_two_neighbours(loop_neighbours[i], loop_neighbours[j])) {
        manual.push_back({i, j});
      }
    }
    candidates.clear();
  };
  for (int j = 0; j < map.nodes.size(); ++j) {
    if (search.cancel) return {};
    if (!tracks.valid(j)) {
      search.advance();
      continue;
    }
    const auto& b = map.nodes[j];
    bounds[j].build(b, search.min_overlap);
    const int x = std::floor(b.pose.translation().x() / radius);
    const int y = std::floor(b.pose.translation().y() / radius);
    for (int u = x - 1; u <= x + 1; ++u) {
      for (int v = y - 1; v <= y + 1; ++v) {
        const auto it = cells.find({u, v});
        if (it == cells.end()) continue;
        for (int i : it->second) {
          if (search.cancel) return {};
          if (!tracks.revisit(i, j)) continue;
          const auto& a = map.nodes[i];
          const bool covered = connected.contains(i, j);
          const bool sampled = tracks.sample[i] && tracks.sample[j] &&
                               (a.pose.translation() - b.pose.translation()).head<2>().norm() <= registration_radius;
          if (covered && !sampled) continue;
          const Pose delta = a.pose.inverse() * b.pose;
          // Same direction, 3D distance, sampling and inclusive threshold as Find.
          const bool check_overlap = delta.translation().squaredNorm() <= map.max_distance * map.max_distance &&
                                     bounds[i].box.squaredExteriorDistance(delta.translation()) <= bounds[j].radius_squared &&
                                     !existing.count({i, j});
          if (!check_overlap && !sampled) continue;
          candidates.push_back({{i, j, check_overlap ? a.coarse : nullptr}, covered, sampled});
          if (candidates.size() == batch_size) process_candidates();
        }
      }
    }
    process_candidates();
    if (search.cancel) return {};
    cells[{x, y}].push_back(j);
    search.advance();
  }

  // Prefer the existing global Find workflow if it can connect the same
  // two passes here. Keep the region in the results exactly once.
  skip_registration.merge();
  manual.erase(std::remove_if(manual.begin(), manual.end(), [&](const auto& h) { return skip_registration.contains(h.target, h.source); }), manual.end());
  Proposals out;
  out.manual = std::move(manual);
  for (const auto& region : regions) out.overlapping.push_back(region.loop);
  std::sort(out.overlapping.begin(), out.overlapping.end(), [](const auto& a, const auto& b) {
    return std::tie(a.target_range.first, a.source_range.first) < std::tie(b.target_range.first, b.source_range.first);
  });
  return out;
}
}  // namespace glim::loops
