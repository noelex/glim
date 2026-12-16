#include "submap_inspector.hpp"
#include "geometry_style.hpp"

#include <algorithm>
#include <fmt/format.h>
#include <glim/viewer/interactive_viewer.hpp>

namespace glim {
namespace {
Eigen::Isometry3d world_from_local(const SubMap& submap, const Eigen::Isometry3d& pose) {
  return pose * submap.T_origin_endpoint_L * submap.frames.front()->T_world_imu.inverse();
}
}  // namespace

void SubmapInspector::geometry_menu() {
  if (!geometry.available) return;
  const auto label = fmt::format("Degeneracy ({})###degeneracy", geometry.intervals.size());
  const auto peak = *std::max_element(geometry.submap_peaks.begin(), geometry.submap_peaks.end());
  if (peak != GeometryState::Normal) ImGui::PushStyleColor(ImGuiCol_Text, geometry_color(peak));
  if (ImGui::MenuItem(label.c_str(), nullptr, geometry_open)) geometry_open = !geometry_open;
  if (peak != GeometryState::Normal) ImGui::PopStyleColor();
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Review weak horizontal constraints and scans with insufficient data");
}

void SubmapInspector::geometry_panel() {
  if (!geometry.available || !geometry_open) return;
  const float unit = ImGui::GetFontSize();
  const auto size = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowPos({16, 3 * unit}, ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize({std::min(46 * unit, size.x - 32), std::min(17 * unit, size.y * 0.6f)}, ImGuiCond_FirstUseEver);
  if (!ImGui::Begin("Degeneracy", &geometry_open)) {
    ImGui::End();
    return;
  }

  if (geometry.intervals.empty()) {
    ImGui::TextDisabled("No sustained warnings in recorded geometry.");
  } else {
    ImGui::TextWrapped("Locate the first affected scan and check the highlighted path for drift.");
    const auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX;
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, {0.6f * unit, 0.3f * unit});
    if (ImGui::BeginTable("intervals", 7, flags)) {
      ImGui::TableSetupScrollFreeze(0, 1);
      for (auto title : {"Peak", "Submaps", "Start", "Total", "Single", "Dual", ""}) ImGui::TableSetupColumn(title);
      ImGui::TableHeadersRow();
      for (int i = 0; i < geometry.intervals.size(); ++i) {
        const auto& interval = geometry.intervals[i];
        const auto first = interval.runs.front().submap;
        const auto last = interval.runs.back().submap;
        const int rec = session(first);
        const double start = v.submaps[sessions[rec].first]->frames.front()->stamp;
        ImGui::PushID(i);
        ImGui::TableNextRow();
        if (geometry_selection == i) ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, IM_COL32(73, 143, 205, 90));
        ImGui::TableNextColumn();
        ImGui::TextColored(geometry_color(interval.peak), "%s", geometry_label(interval.peak));
        if (ImGui::IsItemHovered()) {
          ImGui::SetTooltip("Session %d   %.1f - %.1f s", rec + 1, interval.start - start, interval.end - start);
        }
        ImGui::TableNextColumn();
        if (first == last) ImGui::Text("#%d", first);
        else ImGui::Text("#%d - #%d", first, last);
        ImGui::TableNextColumn();
        ImGui::Text("%.1f s", interval.start - start);
        ImGui::TableNextColumn();
        ImGui::Text("%.1f s", interval.end - interval.start);
        for (double duration : {interval.single_seconds, interval.dual_seconds}) {
          ImGui::TableNextColumn();
          if (duration > 0) ImGui::Text("%.1f s", duration);
          else ImGui::TextDisabled("-");
        }
        ImGui::TableNextColumn();
        if (ImGui::SmallButton("Locate")) {
          jump(first);
          // Override the submap center for the animation started by jump().
          if (selectable(first)) geometry_selection = i;
        }
        ImGui::PopID();
      }
      ImGui::EndTable();
    }
    ImGui::PopStyleVar();
  }
  ImGui::End();
}

Eigen::Vector3f SubmapInspector::focus_position(int id) const {
  const auto& pose = v.submap_poses[id];
  if (geometry_selection >= 0) {
    const auto& run = geometry.intervals[geometry_selection].runs.front();
    if (run.submap == id) {
      const auto& submap = *v.submaps[id];
      return (world_from_local(submap, pose) * submap.frames[run.first]->T_world_imu.translation()).cast<float>();
    }
  }
  return pose.translation().cast<float>();
}

void SubmapInspector::draw_geometry(const inspector::Projection& projection) const {
  auto draw = ImGui::GetBackgroundDrawList();
  ImVec2 previous{};
  bool connected = false;
  for (const auto& run : geometry.intervals[geometry_selection].runs) {
    if (!show_drawable(run.submap)) {
      connected = false;
      continue;
    }
    const auto& submap = *v.submaps[run.submap];
    const auto world = world_from_local(submap, v.submap_poses[run.submap]);
    const auto color = ImGui::ColorConvertFloat4ToU32(geometry_color(run.state));
    for (size_t i = run.first; i <= run.last; ++i) {
      Eigen::Vector2f screen;
      if (!projection.project((world * submap.frames[i]->T_world_imu.translation()).cast<float>(), screen)) {
        connected = false;
        continue;
      }
      const ImVec2 point{screen.x(), screen.y()};
      if (connected) {
        draw->AddLine(previous, point, IM_COL32(15, 16, 21, 210), 7);
        draw->AddLine(previous, point, color, 4);
      } else {
        draw->AddCircleFilled(point, 6, color);
      }
      previous = point;
      connected = true;
    }
  }
}
}  // namespace glim
