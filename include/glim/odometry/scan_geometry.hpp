#pragma once

#include <array>
#include <optional>
#include <vector>
#include <Eigen/Core>

namespace glim {
struct EstimationFrame;

// Upper triangle in row-major order, [rotation, translation]. The origin is
// the LiDAR and the axes are leveled with the gravity used to deskew this scan.
struct ScanGeometry {
  static constexpr const char* key = "glim.scan_geometry";
  using Upper = std::array<float, 21>;
  Upper upper{};
  bool after_empty_scan = false;

  static ScanGeometry compute(const EstimationFrame& frame, const Eigen::Vector3d& down);
  int normal_count() const;
  Eigen::Vector2d horizontal_eigenvalues() const;
};

enum class GeometryState { Normal, Insufficient, Single, Dual };

// Shared by the live display and archive inspection. All times are scan stamps.
// Transitions are confirmed with a delay, then dated back to the first sample.
class GeometryMonitor {
public:
  struct Transition {
    GeometryState state;
    double start;
  };
  // A single scan can confirm several phases. Apply them in order.
  std::vector<Transition> update(double stamp, const ScanGeometry& geometry);
  GeometryState state() const { return current; }
  double since() const { return phase_start; }
  double interval_since() const { return interval_start; }
  double duration() const { return current == GeometryState::Normal ? 0 : last_stamp - interval_start; }

private:
  GeometryState current = GeometryState::Normal;
  double phase_start = 0, interval_start = 0, last_stamp = 0;
  std::optional<double> sparse, valid, weak, strong, dual, not_dual;
};
}  // namespace glim
