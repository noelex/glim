#pragma once

#include <glim/odometry/scan_geometry.hpp>
#include <imgui.h>

namespace glim {
inline const char* geometry_label(GeometryState state) {
  switch (state) {
    case GeometryState::Single: return "Single-axis degeneracy";
    case GeometryState::Dual: return "Dual-axis degeneracy";
    case GeometryState::Insufficient: return "Insufficient geometry data";
    default: return "Normal";
  }
}

inline ImVec4 geometry_color(GeometryState state) {
  switch (state) {
    case GeometryState::Single: return {1.0f, 0.82f, 0.23f, 1};
    case GeometryState::Dual: return {1.0f, 0.32f, 0.28f, 1};
    case GeometryState::Insufficient: return {0.76f, 0.79f, 0.83f, 1};
    default: return {0.39f, 0.92f, 0.64f, 1};
  }
}
}  // namespace glim
