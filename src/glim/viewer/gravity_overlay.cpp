#include "gravity_overlay.hpp"

#include <glim/mapping/sub_map.hpp>
#include <imgui.h>

namespace glim::gravity {

static std::optional<Eigen::Vector3d> to_odometry(const SubMap& submap, const Eigen::Vector3d& local_down) {
  if (submap.frames.empty() || submap.odom_frames.size() != submap.frames.size()) return std::nullopt;
  const auto& center = submap.origin_odom_frame();
  if (!center || center->frame_id != FrameID::IMU) return std::nullopt;
  const Eigen::Vector3d odom_down = center->T_world_imu.linear() * local_down;
  if (!odom_down.allFinite() || std::abs(odom_down.norm() - 1) > 1e-3) return std::nullopt;
  return odom_down;
}

std::optional<Observation> observation(const SubMap& submap) {
  if (!submap.gravity) return std::nullopt;
  const auto down = to_odometry(submap, submap.gravity->direction);
  if (!down) return std::nullopt;
  return Observation{submap.gravity->direction, tilt(*down)};
}

std::optional<Eigen::Vector3d> map_down_in_odometry(const SubMap& submap) {
  // Both poses refer to the same center IMU.
  return to_odometry(submap, submap.T_world_origin.linear().transpose() * -Eigen::Vector3d::UnitZ());
}

static ImU32 color(double degrees) {
  constexpr ImVec4 stops[] = {{0.21f, 0.93f, 0.49f, 1}, {1, 0.87f, 0.15f, 1}, {1, 0.51f, 0.08f, 1}, {1, 0.20f, 0.22f, 1}};
  const double t = std::clamp(degrees < 1.0 ? 2 * degrees : 1 + degrees, 0.0, 3.0);
  const int i = std::min(2, int(t));
  const auto a = stops[i], b = stops[i + 1];
  const float w = t - i;
  return ImGui::ColorConvertFloat4ToU32({a.x + w * (b.x - a.x), a.y + w * (b.y - a.y), a.z + w * (b.z - a.z), 1});
}

void legend() {
  ImGui::TextUnformatted("Local tilt correction");
  const auto origin = ImGui::GetCursorScreenPos();
  const float width = ImGui::GetFontSize() * 12;
  for (int i = 0; i < 4; ++i) {
    const auto a = color(i * 0.5), b = color((i + 1) * 0.5);
    ImGui::GetWindowDrawList()->AddRectFilledMultiColor({origin.x + width * i / 4, origin.y},
      {origin.x + width * (i + 1) / 4, origin.y + 6}, a, b, b, a);
  }
  ImGui::Dummy({width, 6});
  ImGui::TextDisabled("0 deg");
  ImGui::SameLine(0, width - ImGui::CalcTextSize("0 deg2+ deg").x);
  ImGui::TextDisabled("2+ deg");
}

void details(const Observation& sample, const Eigen::Matrix3d& rotation) {
  ImGui::Text("Tilt correction    %.3f deg", sample.correction);
  ImGui::Text("Gravity residual   %.3f deg", tilt(rotation * sample.local_down));
}

Overlay::Overlay(const inspector::Projection& view)
: projection(view), spacing(std::max(24.0f, ImGui::GetFontSize() * 2.4f)), cols(1 + int(view.size.x() / spacing)) {}

void Overlay::add(int id, const Observation& sample, const Eigen::Isometry3d& pose, bool priority) {
  Arrow arrow;
  if (!projection.project(pose.translation().cast<float>(), arrow.from) ||
      (arrow.from.array() < 0).any() || (arrow.from.array() >= projection.size.array()).any()) return;
  // One meter in the measured direction, transformed by the latest graph pose.
  if (!projection.project((pose * sample.local_down).cast<float>(), arrow.to)) return;
  arrow.id = id;
  arrow.correction = sample.correction;
  arrow.priority = priority;
  arrows.push_back(arrow);
}

int Overlay::draw() {
  auto draw = ImGui::GetBackgroundDrawList();
  const auto& io = ImGui::GetIO();
  const Eigen::Vector2f cursor(io.MousePos.x, io.MousePos.y);
  float best = 8 * 8;
  int hot = -1;
  if (!io.WantCaptureMouse && !ImGui::IsMouseDragging(0) && !ImGui::IsMouseDragging(1)) {
    for (const auto& arrow : arrows) {
      const Eigen::Vector2f d = arrow.to - arrow.from;
      const float t = std::clamp((cursor - arrow.from).dot(d) / std::max(d.squaredNorm(), 1e-6f), 0.0f, 1.0f);
      const float dist = (cursor - arrow.from - t * d).squaredNorm();
      if (dist < best) {
        best = dist;
        hot = arrow.id;
      }
    }
  }
  std::vector<bool> occupied(cols * (1 + int(projection.size.y() / spacing)));
  for (const bool priority : {false, true}) {
    for (const auto& arrow : arrows) {
      if (priority != (arrow.priority || hot == arrow.id)) continue;
      const int cell = int(arrow.from.x() / spacing) + cols * int(arrow.from.y() / spacing);
      if (!priority && occupied[cell]) continue;
      occupied[cell] = true;
      const ImU32 tint = color(arrow.correction);
      const ImVec2 start(arrow.from.x(), arrow.from.y()), end(arrow.to.x(), arrow.to.y());
      const Eigen::Vector2f d = arrow.to - arrow.from;
      const float length = d.norm();
      const float width = priority ? 3.5f : 2.2f;
      if (length < 4) {
        // Looking along the arrow. Do not invent an in-plane direction.
        draw->AddCircleFilled(start, width + 2, IM_COL32_BLACK);
        draw->AddCircleFilled(start, width + 1, tint);
        continue;
      }
      const Eigen::Vector2f tip = d * (std::min(10.0f, 0.55f * length) / length);
      const Eigen::Vector2f base = arrow.to - tip;
      const Eigen::Vector2f wing(-tip.y() * 0.52f, tip.x() * 0.52f);
      draw->AddLine(start, end, IM_COL32(0, 0, 0, 200), width + 2);
      draw->AddLine(start, end, tint, width);
      draw->AddTriangleFilled(end, {base.x() + wing.x(), base.y() + wing.y()}, {base.x() - wing.x(), base.y() - wing.y()}, tint);
    }
  }
  return hot;
}
}  // namespace glim::gravity
