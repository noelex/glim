#pragma once

#include "submap_navigation.hpp"
#include <optional>
#include <Eigen/Geometry>

namespace glim {
struct SubMap;

namespace gravity {

inline double tilt(const Eigen::Vector3d& down) {
  return std::atan2(down.head<2>().norm(), -down.z()) * (180.0 / M_PI);
}

// Project angular distance from down onto the odometry X/Y plane.
inline Eigen::Vector2f inclination(const Eigen::Vector3d& down) {
  return (down.head<2>().normalized() * tilt(down)).cast<float>();
}

struct Observation {
  Eigen::Vector3d local_down;
  double correction;
};
std::optional<Observation> observation(const SubMap& submap);
std::optional<Eigen::Vector3d> map_down_in_odometry(const SubMap& submap);
void details(const Observation& sample, const Eigen::Matrix3d& rotation);
void legend();

// Draw projected world-space arrows outside the picking buffer. Keep hovered
// and selected submaps visible even when several origins share a screen cell.
class Overlay {
public:
  explicit Overlay(const inspector::Projection& projection);
  void add(int id, const Observation& sample, const Eigen::Isometry3d& pose, bool priority = false);
  int draw();

private:
  struct Arrow {
    int id;
    Eigen::Vector2f from, to;
    double correction;
    bool priority;
  };
  inspector::Projection projection;
  std::vector<Arrow> arrows;
  float spacing;
  int cols;
};
}  // namespace gravity
}  // namespace glim
