#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <Eigen/Geometry>
#include <gtsam_points/types/gaussian_voxelmap.hpp>
#include <glim/mapping/graph_metadata.hpp>

namespace gtsam {
class NonlinearFactor;
}

namespace glim {

// Snapshot taken on the mapping thread. Registration never reads mutable
// SubMap poses, touches the smoother, or holds the graph lock.
struct LoopSnapshot {
  struct Node {
    int recording = -1;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    gtsam_points::PointCloud::ConstPtr cloud;  // null for a pruned submap
    gtsam_points::PointCloud::ConstPtr sampled;
    gtsam_points::GaussianVoxelMap::ConstPtr coarse;
  };
  struct Edge {
    int target, source;
    // Empty for relative poses and GICP. VGICP keeps the active target
    // level so detection can check whether it still has inliers.
    gtsam_points::GaussianVoxelMap::ConstPtr voxels;
  };
  double max_distance = 100.0;
  std::vector<Node> nodes;
  std::vector<Edge> edges;
};

// Only these constraints prevent Find from adding a registration for the pair.
std::optional<LoopSnapshot::Edge> submap_registration_edge(const gtsam::NonlinearFactor* factor);

enum class LoopKind { Manual, Overlapping, Review };

struct MissingLoop {
  // One representative pair for Locate. Only Manual and Review have an alignment.
  int target, source;
  LoopKind kind;
  Eigen::Isometry3d target_from_source = Eigen::Isometry3d::Identity();
  double inlier_fraction = 0;

  // Inclusive spans may contain gaps. Count only pairs that Find can actually add.
  SubmapRange target_range{target, target};
  SubmapRange source_range{source, source};
  std::size_t pair_count = 1;
};

struct LoopSearch {
  struct Progress {
    std::string stage = "Preparing map snapshot";
    std::size_t completed = 0;
    std::size_t total = 0;
    double percent = 0;
  };

  std::atomic_bool cancel{false};
  std::atomic_int percent{0};
  double min_overlap = 0.2;
  int threads = 4;

  // Read the stage and its counters together, including during parallel registration.
  Progress progress() const;
  void begin_stage(const char* stage, int first, int last, std::size_t total = 0);
  void advance(std::size_t count = 1);

private:
  mutable std::mutex progress_mutex;
  Progress current;
  int first_percent = 0;
  int last_percent = 0;
};

// No graph edits. Empty output on cancellation.
std::vector<MissingLoop> detect_missing_loops(const LoopSnapshot& map, LoopSearch& search);
bool same_loop_region(const LoopSnapshot& map, const MissingLoop& a, const MissingLoop& b);

}  // namespace glim
