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
  // Weak translation axis in the leveled plane, undefined for an isotropic scan.
  std::optional<Eigen::Vector2d> weak_horizontal_direction() const;
};

// Live only. Strength is averaged over matches in units of a planar tangent.
struct HorizontalConstraints {
  static constexpr const char* key = "glim.horizontal_constraints";
  struct Axis {
    double strength;
    double tangent_fraction;
  };
  Axis strong, weak;
  double full_scale;
  // Unoriented line in the same gravity-leveled odometry plane as ScanGeometry.
  Eigen::Vector2d weak_direction;

  static std::optional<HorizontalConstraints> compute(
    const ScanGeometry& scan,
    const Eigen::Matrix2d& horizontal_hessian,
    int matches,
    const Eigen::Vector3d& plane_variances);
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
