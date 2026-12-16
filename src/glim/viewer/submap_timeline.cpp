#include "submap_inspector.hpp"
#include "gravity_overlay.hpp"
#include "geometry_style.hpp"

#include <charconv>
#include <cstdio>
#include <glim/viewer/interactive_viewer.hpp>
#include <imgui.h>

namespace glim {
namespace {
constexpr ImU32 dark = IM_COL32(19, 25, 34, 255);
constexpr ImU32 muted = IM_COL32(73, 79, 90, 255);

ImU32 tint(const Eigen::Vector4f& color) {
  return ImGui::ColorConvertFloat4ToU32({color.x(), color.y(), color.z(), 1});
}

std::string elapsed(double stamp) {
  const int seconds = std::max(0, static_cast<int>(stamp));
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", seconds / 3600, (seconds / 60) % 60, seconds % 60);
  return buf;
}
}  // namespace

void SubmapInspector::tooltip(int id, bool show_candidates) const {
  ImGui::BeginTooltip();
  if (v.is_unavailable_submap(id)) {
    ImGui::Text("Pruned #%d", id);
  } else {
    ImGui::Text("Submap #%d", id);
    if (show_candidates && candidates.ids.size() > 1) {
      ImGui::SameLine();
      ImGui::TextDisabled("(%d/%zu)  Alt + wheel", candidates.index + 1, candidates.ids.size());
    }
    if (offline && id < recording.size()) {
      const int rec = session(id);
      const auto& frames = v.submaps[id]->frames;
      const double start = v.submaps[sessions[rec].first]->frames.front()->stamp;
      const double t0 = frames.front()->stamp, t1 = frames.back()->stamp;
      ImGui::Text("Session %d   %zu frame%s", rec + 1, frames.size(), frames.size() == 1 ? "" : "s");
      ImGui::Text("%s - %s  (%.1f s)", elapsed(t0 - start).c_str(), elapsed(t1 - start).c_str(), t1 - t0);
      if (!selectable(id)) ImGui::TextDisabled("Hidden");
      if (id < geometry.submap_peaks.size() && geometry.submap_peaks[id] != GeometryState::Normal) {
        const auto peak = geometry.submap_peaks[id];
        ImGui::TextColored(geometry_color(peak), "%s", geometry_label(peak));
      }
      if (auto sample = gravity::observation(*v.submaps[id])) gravity::details(*sample, v.submap_poses[id].linear());
      else ImGui::TextDisabled("Gravity unavailable");
    }
  }
  ImGui::EndTooltip();
}

void SubmapInspector::timeline() {
  auto& io = ImGui::GetIO();
  const auto& style = ImGui::GetStyle();
  const float line = ImGui::GetFrameHeight();
  const float h = 2 * style.WindowPadding.y + 2 * style.ItemSpacing.y + line * 3 + 12;
  ImGui::SetNextWindowPos({0, io.DisplaySize.y - h});
  ImGui::SetNextWindowSize({io.DisplaySize.x, h});
  const auto flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing |
                     ImGuiWindowFlags_NoScrollWithMouse;
  if (!ImGui::Begin("##submap_timeline", nullptr, flags)) {
    ImGui::End();
    return;
  }

  const auto step = [&](int direction) {
    const int id = current().step(current().selected, direction, [this](int id) { return selectable(id); });
    if (id >= 0) select(id, Scroll::Edge);
  };
  if (ImGui::ArrowButton("Previous", ImGuiDir_Left)) step(-1);
  ImGui::SameLine();
  if (ImGui::ArrowButton("Next", ImGuiDir_Right)) step(1);
  ImGui::SameLine();
  const float input_x = ImGui::GetCursorPosX() + ImGui::CalcTextSize("Selected").x + style.ItemSpacing.x;
  if (current().selected >= 0)
    ImGui::TextColored({1, 0.55f, 1, 1}, "Selected");
  else
    ImGui::TextUnformatted("Submap");
  ImGui::SameLine(input_x);
  ImGui::SetNextItemWidth(76);
  if (
    ImGui::InputTextWithHint(
      "##jump",
      "ID",
      jump_input.data(),
      jump_input.size(),
      ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll | ImGuiInputTextFlags_CharsDecimal)) {
    int id = -1;
    const char* end = jump_input.data() + std::char_traits<char>::length(jump_input.data());
    const auto parsed = std::from_chars(jump_input.data(), end, id);
    jump(parsed.ec == std::errc() && parsed.ptr == end ? id : -1);
  } else if (ImGui::IsItemDeactivated()) {
    sync_input();
  }

  auto& m = current();
  const int count = m.end - m.first;
  ImGui::SameLine();
  ImGui::TextDisabled("#%d - #%d", m.first, m.end - 1);
  ImGui::SameLine();
  ImGui::BeginDisabled(m.selected < 0);
  if (ImGui::Button("Focus")) focus(m.selected);
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (ImGui::Button("-")) m.zoom(m.pitch / 1.25f, m.width / 2);
  ImGui::SameLine();
  if (ImGui::Button("+")) m.zoom(m.pitch * 1.25f, m.width / 2);
  if (!message.empty() && ImGui::GetTime() < message_until) {
    ImGui::SameLine();
    ImGui::TextColored({1.0f, 0.65f, 0.2f, 1}, "%s", message.c_str());
  }
  m.width = std::max(1.0f, ImGui::GetContentRegionAvail().x);
  m.pitch = std::max(m.pitch, std::min(100.0f, m.width / count));
  m.pan(m.left);
  auto draw = ImGui::GetWindowDrawList();
  const auto bar = ImGui::GetCursorScreenPos();
  const float over_h = line - 3;
  const float scale = m.width / count;
  const auto overview_x = [&](float id) { return bar.x + (id - m.first) * scale; };
  ImGui::InvisibleButton("##overview", {m.width, over_h});
  const float pointer = io.MousePos.x - bar.x;
  const float over_id = m.first + pointer / scale;
  if (ImGui::IsItemActivated()) {
    const bool dragging_overview = m.left <= over_id && over_id < m.left + m.span();
    drag_offset = dragging_overview ? over_id - m.left : m.span() / 2;
    const int id = std::clamp(int(over_id), m.first, m.end - 1);
    if (selectable(id)) select(id, dragging_overview ? Scroll::Keep : Scroll::Center);
  }
  if (ImGui::IsItemActive() && ImGui::IsMouseDragging(0)) m.pan(over_id - drag_offset);
  const auto inspect_cell = [&](int id) {
    tooltip(id, false);
    if (!selectable(id)) return;
    timeline_hover = id;
    if (ImGui::IsMouseClicked(1)) timeline_pressed = id;
    if (ImGui::IsMouseReleased(1) && timeline_pressed == id && io.MouseDragMaxDistanceSqr[1] < io.MouseDragThreshold * io.MouseDragThreshold) open_context(id);
  };
  if (ImGui::IsItemHovered()) inspect_cell(std::clamp(int(over_id), m.first, m.end - 1));

  const auto cell_color = [&](int id) {
    if (!selectable(id)) return muted;
    if (v.is_orphaned_submap(id)) return IM_COL32(255, 0, 0, 255);
    if (selected_for_pruning(id)) return IM_COL32(255, 152, 0, 255);
    return tint(color(id));
  };

  const auto warning = [&](int id) {
    return id < geometry.submap_peaks.size() && selectable(id) ? geometry.submap_peaks[id] : GeometryState::Normal;
  };
  // Keep the session and pruning colors visible alongside the warning stripe.
  for (int x = 0; x < int(m.width); ++x) {
    const int first = std::min(m.end - 1, m.first + int(x / scale));
    const int end = std::min(m.end, m.first + int(std::ceil((x + 1) / scale)));
    ImU32 c = cell_color(first);
    auto peak = GeometryState::Normal;
    for (int id = first; id < end; ++id) {
      peak = std::max(peak, warning(id));
      if (v.is_unavailable_submap(id)) {
        c = dark;
      }
    }
    draw->AddRectFilled({bar.x + x, bar.y}, {bar.x + x + 1, bar.y + over_h}, c);
    if (peak != GeometryState::Normal) {
      draw->AddRectFilled({bar.x + x, bar.y + over_h * 0.55f}, {bar.x + x + 1, bar.y + over_h}, ImGui::ColorConvertFloat4ToU32(geometry_color(peak)));
    }
  }
  for (const auto& session : sessions) {
    if (session.first > m.first && m.contains(session.first)) {
      const float x = overview_x(session.first);
      draw->AddLine({x, bar.y}, {x, bar.y + over_h}, IM_COL32_WHITE, 2);
    }
  }
  const float x1 = overview_x(m.left);
  const float x2 = std::min(bar.x + m.width, x1 + scale * m.span());
  draw->AddRectFilled(bar, {x1, bar.y + over_h}, IM_COL32(0, 0, 0, 110));
  draw->AddRectFilled({x2, bar.y}, {bar.x + m.width, bar.y + over_h}, IM_COL32(0, 0, 0, 110));
  draw->AddRect({x1, bar.y}, {x2, bar.y + over_h}, IM_COL32_WHITE, 0, 0, 2);

  const auto detail = ImGui::GetCursorScreenPos();
  const float height = line + 15;
  ImGui::InvisibleButton("##detail", {m.width, height}, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle);
  const bool hovered = ImGui::IsItemHovered();
  if (hovered && io.MouseWheel) m.zoom(m.pitch * std::pow(1.2f, io.MouseWheel), pointer);
  if (ImGui::IsItemActive() && ImGui::IsMouseDragging(2)) m.pan(m.left - io.MouseDelta.x / m.pitch);
  if (hovered && pointer < m.x(m.end)) {
    const int id = m.at(pointer);
    if (ImGui::IsMouseClicked(0)) select(id, Scroll::Keep);
    inspect_cell(id);
  }
  if (ImGui::IsItemActive() && ImGui::IsMouseDragging(0)) {
    const float edge = std::min(45.0f, m.width / 4);
    const float speed = std::max(0.0f, pointer - m.width + edge) - std::max(0.0f, edge - pointer);
    m.pan(m.left + std::clamp(speed / edge, -1.0f, 1.0f) * io.DeltaTime * 640 / m.pitch);
    const int id = m.at(pointer);
    if (id != m.selected) select(id, Scroll::Keep);
  }

  if (!io.MouseDown[1]) timeline_pressed = -1;
  const int hover = timeline_hover >= 0 ? timeline_hover : hover_id;
  if (m.contains(hover) && hover != m.selected) {
    const float x = overview_x(hover + 0.5f);
    draw->AddLine({x, bar.y - 1}, {x, bar.y + over_h + 1}, hover_color, 3);
  }
  if (m.contains(m.selected)) {
    const float x = overview_x(m.selected + 0.5f);
    draw->AddLine({x, bar.y - 1}, {x, bar.y + over_h + 1}, magenta, 3);
    draw->AddTriangleFilled({x - 6, bar.y}, {x + 6, bar.y}, {x, bar.y + 10}, IM_COL32_WHITE);
  }
  draw->PushClipRect(detail, {detail.x + m.width, detail.y + height}, true);
  draw->AddRectFilled(detail, {detail.x + m.width, detail.y + height}, dark);
  const int stride = std::max(1, int(std::ceil((ImGui::CalcTextSize("#00000").x + 8) / m.pitch)));
  for (int id = int(m.left); id < m.end && m.x(id) < m.width; ++id) {
    const float x = detail.x + m.x(id);
    const bool pruned = v.is_unavailable_submap(id);
    const bool selected = id == m.selected;
    const ImU32 c = selected ? magenta : id == hover ? hover_color : cell_color(id);
    draw->AddRectFilled({x, detail.y}, {x + m.pitch - 1, detail.y + 10}, c);
    if (const auto peak = warning(id); peak != GeometryState::Normal) {
      draw->AddRectFilled({x, detail.y + 5}, {x + m.pitch - 1, detail.y + 11}, ImGui::ColorConvertFloat4ToU32(geometry_color(peak)));
    }
    if (pruned) {
      for (float px = x; px + 3 < x + m.pitch; px += 5) draw->AddLine({px, detail.y + 10}, {px + 3, detail.y}, dark);
    }
    if (selected || id == hover) draw->AddRect({x, detail.y}, {x + m.pitch - 1, detail.y + height}, selected ? IM_COL32_WHITE : hover_color, 0, 0, 2);
    if (id > m.first && session(id) != session(id - 1)) draw->AddLine({x, detail.y}, {x, detail.y + height}, IM_COL32_WHITE, 2);
    if (id % stride == 0) {
      char label[24];
      std::snprintf(label, sizeof(label), "#%d", id);
      draw->AddText({x + 2, detail.y + 13}, pruned ? muted : IM_COL32_WHITE, label);
    }
  }
  draw->PopClipRect();
  ImGui::End();
}
}  // namespace glim
