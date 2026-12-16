#include "loop_search.hpp"

#include <algorithm>
#include <cmath>

namespace glim::loops {
namespace {

int bits(uint64_t mask) {
  return __builtin_popcountll(mask);
}

int cell(int x, int y) {
  return (y + 32) * 64 + x + 32;
}

constexpr int xy_limit = 15;
constexpr int width = 2 * xy_limit + 1;

struct Peak {
  int x = 0, y = 0, z = 0;
  int matches = 0;
  double yaw = 0;
};

// At a proposed planar offset, correlate the vertical profiles without
// assuming the two sensors were ever at the same height.
Peak vertical(const Projection& a, const std::vector<Projection::Column>& rotated, int dx, int dy, double yaw, double dz) {
  Peak best;
  std::array<int, 61> scores{};
  for (const auto& col : rotated) {
    const int x = col.x + dx, y = col.y + dy;
    if (x < -32 || y < -32 || x >= 32 || y >= 32) continue;
    const auto mask = a.grid[cell(x, y)];
    if (!mask) continue;
    const int base = std::lround(dz);
    for (int z = std::max(-30, -63 - base); z <= std::min(30, 63 - base); ++z) {
      const int shift = base + z;
      const auto shifted = shift < 0 ? col.heights >> -shift : col.heights << shift;
      scores[z + 30] += bits(mask & shifted);
    }
  }
  for (int z = -30; z <= 30; ++z) {
    const int n = scores[z + 30];
    if (n > best.matches) best = {dx, dy, z, n, yaw};
  }
  return best;
}
}  // namespace

Projection project(const Node& node, const Points& normals) {
  Projection result;
  const Eigen::Matrix3f R = node.pose.linear().cast<float>();
  for (size_t i = 0; i < normals.size(); ++i) {
    if (normals[i].squaredNorm() < 0.5f || std::abs(R.row(2).dot(normals[i])) > 0.75f) continue;
    const Eigen::Vector3f p = R * node.cloud->points[i].head<3>().cast<float>();
    if (!(p.cwiseAbs().maxCoeff() < 31.5f)) continue;
    const int x = std::lround(p.x()), y = std::lround(p.y()), z = std::lround(p.z());
    result.grid[cell(x, y)] |= uint64_t{1} << (z + 32);
  }
  for (int y = -32; y < 32; ++y) {
    for (int x = -32; x < 32; ++x) {
      const auto mask = result.grid[cell(x, y)];
      if (!mask) continue;
      result.columns.push_back({x, y, mask});
      result.count += bits(mask);
    }
  }
  // Limit the XY voting cost, retaining the full target grid for Z.
  auto& cols = result.columns;
  if (cols.size() > 144) {
    std::partial_sort(cols.begin(), cols.begin() + 144, cols.end(), [](const auto& a, const auto& b) {
      const int diff = bits(a.heights) - bits(b.heights);
      if (diff) return diff > 0;
      return a.x * a.x + a.y * a.y < b.x * b.x + b.y * b.y;
    });
    cols.resize(144);
  }
  return result;
}

void correlate(const LoopSnapshot& map, const std::vector<Projection>& projections, Hypothesis& pair) {
  const auto& a = projections[pair.target];
  const auto& b = projections[pair.source];
  if (std::min(a.count, b.count) < 50) return;
  const auto& first = map.nodes[pair.target].pose;
  const auto& second = map.nodes[pair.source].pose;
  const Eigen::Vector3d d = second.translation() - first.translation();
  Peak best;
  std::vector<Projection::Column> rotated;
  rotated.reserve(b.columns.size());
  int total = 0;
  for (const auto& col : b.columns) total += bits(col.heights);
  for (int step = 0; step <= 10; ++step) {
    const double angle = (step % 2 ? step + 1 : -step) * M_PI / 180.0;
    const double c = std::cos(angle), s = std::sin(angle);
    rotated.clear();
    for (const auto& col : b.columns) {
      rotated.push_back({static_cast<int>(std::lround(c * col.x - s * col.y + d.x())),
                         static_cast<int>(std::lround(s * col.x + c * col.y + d.y())), col.heights});
    }
    if (step == 0) {
      best = vertical(a, rotated, 0, 0, 0, d.z());
      if (best.matches > 0.65 * total) break;
    }
    // Sparse cross-correlation in XY. Weight tall columns more strongly
    // while capping the influence of a single tree or post.
    std::array<int, width * width> votes{};
    for (const auto& u : a.columns) {
      const int weight = std::min(6, bits(u.heights));
      for (const auto& v : rotated) {
        const int x = u.x - v.x + xy_limit, y = u.y - v.y + xy_limit;
        if (static_cast<unsigned>(x) < width && static_cast<unsigned>(y) < width)
          votes[y * width + x] += std::min(weight, bits(v.heights));
      }
    }
    const int index = std::max_element(votes.begin(), votes.end()) - votes.begin();
    const auto proposal = vertical(a, rotated, index % width - xy_limit, index / width - xy_limit, angle, d.z());
    if (proposal.matches > best.matches) best = proposal;
  }
  if (best.matches < 24) return;
  Pose aligned = second;
  aligned.linear() = Eigen::AngleAxisd(best.yaw, Eigen::Vector3d::UnitZ()) * second.linear();
  aligned.translation() += Eigen::Vector3d(best.x, best.y, best.z);
  pair.initial = first.inverse() * aligned;
  pair.score = double(best.matches) / total;
}
}  // namespace glim::loops
