#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <Eigen/Core>

namespace glim::inspector {

// Coordinates along both timelines are continuous global IDs. Cell i spans [i, i+1).
struct Timeline {
  int first = 0;
  int end = 0;
  float width = 1;
  float left = 0;
  float pitch = 20;
  int selected = -1;

  int target(int hovered) const { return selected >= 0 ? selected : hovered; }
  bool contains(int id) const { return id >= first && id < end; }
  float span() const { return width / pitch; }
  float x(float id) const { return (id - left) * pitch; }
  int at(float x) const { return std::clamp(static_cast<int>(std::floor(left + x / pitch)), first, end - 1); }

  void pan(float start) { left = std::clamp(start, float(first), std::max(float(first), end - span())); }

  void zoom(float pixels, float anchor) {
    const float id = left + anchor / pitch;
    pitch = std::clamp(pixels, 3.0f, 100.0f);
    pan(id - anchor / pitch);
  }

  void reveal(int id, bool center) {
    const float margin = std::min(2.5f, span() * 0.5f);
    if (center) {
      pan(id + 0.5f - span() * 0.5f);
    } else if (id + 0.5f < left + margin) {
      pan(id + 0.5f - margin);
    } else if (id + 0.5f > left + span() - margin) {
      pan(id + 0.5f + margin - span());
    }
  }

  template <typename Visible>
  int step(int from, int direction, Visible visible) const {
    int id = contains(from) ? from + direction : (direction > 0 ? first : end - 1);
    for (; contains(id); id += direction) {
      if (visible(id)) return id;
    }
    return -1;
  }
};

struct Marker {
  int id;
  Eigen::Vector2f center;
  float radius;

  bool hit(const Eigen::Vector2f& cursor) const {
    const float r = std::max(radius, 12.0f);
    return (center - cursor).squaredNorm() <= r * r;
  }
};

// Projection and hit testing share the same logical (ImGui) pixel space, including on HiDPI displays.
struct Projection {
  Eigen::Matrix4f matrix;
  Eigen::Vector2f size;
  float scale;

  bool project(const Eigen::Vector3f& world, Eigen::Vector2f& screen, float* radius = nullptr) const {
    const Eigen::Vector4f p = matrix * Eigen::Vector4f(world.x(), world.y(), world.z(), 1);
    if (!(p.w() > 0 && std::abs(p.z()) <= p.w())) return false;
    screen = {0.5f * size.x() * (1 + p.x() / p.w()), 0.5f * size.y() * (1 - p.y() / p.w())};
    if (radius) *radius = scale / p.w();
    return true;
  }
};

struct Candidates {
  std::vector<int> ids;
  int index = 0;
  Eigen::Vector2f anchor = Eigen::Vector2f::Zero();
  bool cycling = false;

  int current() const { return ids.empty() ? -1 : ids[index]; }

  void update(const std::vector<Marker>& markers, const Eigen::Vector2f& cursor) {
    // Focusing can move the scene under a stationary cursor. Keep the cycled
    // target through small hand movements only while it is still a hit.
    const int previous = cycling && (cursor - anchor).squaredNorm() < 9.0f ? current() : -1;
    cycling = false;
    ids.clear();
    float nearest = std::numeric_limits<float>::infinity();
    for (const auto& m : markers) {
      if (!m.hit(cursor)) continue;
      const float d = (m.center - cursor).squaredNorm();
      if (m.id == previous) {
        cycling = true;
        index = ids.size();
      } else if (!cycling && d < nearest) {
        nearest = d;
        index = ids.size();
      }
      ids.push_back(m.id);
    }
    if (!cycling) anchor = cursor;
  }

  void cycle(int step) {
    if (ids.size() < 2) return;
    cycling = true;
    const int n = static_cast<int>(ids.size());
    index = (index + step + n) % n;
  }

  // After rotating away from the selection we can still cycle its group,
  // but never let that group replace a marker under the cursor.
  Candidates cycle_or_resume(int step, const Candidates& selected) {
    if (!ids.empty()) {
      cycle(step);
      return *this;
    }
    auto saved = selected;
    saved.cycle(step);
    return saved;
  }
};

}  // namespace glim::inspector
