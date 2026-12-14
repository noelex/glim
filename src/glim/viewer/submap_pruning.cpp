#include "submap_inspector.hpp"

#include <charconv>
#include <cstdio>
#include <glim/viewer/interactive_viewer.hpp>

namespace glim {
namespace {
constexpr const char* map_names[] = {"Current map", "Incoming map"};
constexpr const char* window_title = "Submap Pruning";

// InputInt retains the last parseable prefix when the field is cleared.
// Treat an empty, partial or out-of-range number as an invalid endpoint.
bool input_endpoint(const char* label, int& id) {
  char text[16] = {};
  if (id >= 0) std::snprintf(text, sizeof(text), "%d", id);
  ImGui::SetNextItemWidth(88.0f);
  if (!ImGui::InputText(label, text, sizeof(text), ImGuiInputTextFlags_AutoSelectAll | ImGuiInputTextFlags_CharsDecimal)) return false;
  const char* end = text + std::char_traits<char>::length(text);
  const auto result = std::from_chars(text, end, id);
  if (result.ec != std::errc() || result.ptr != end) id = -1;
  return true;
}
}  // namespace

bool SubmapInspector::selected_for_pruning(int id) const {
  return pruning[0].contains(id) || pruning[1].contains(id);
}

std::vector<SubmapRange> SubmapInspector::prune_ranges() const {
  return union_submap_ranges(pruning[0].ranges(), pruning[1].ranges());
}

void SubmapInspector::reset_pruning() {
  pruning = {};
  pruning_open = false;
  hide_selected_submaps = false;
}

void SubmapInspector::pruning_changed() {
  invalidate_hover();
  v.scene_dirty = true;
}

void SubmapInspector::pruning_controls() {
  if (ImGui::Button("Prune submaps...")) {
    pruning_open = true;
    ImGui::SetWindowCollapsed(window_title, false);
    ImGui::SetWindowFocus(window_title);
  }
  if (pruning[0].empty() && pruning[1].empty()) return;

  ImGui::SameLine();
  if (ImGui::Button("Discard")) {
    pruning = {};
    pruning_changed();
  }
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Discard pending ranges and endpoints on both maps.");

  ImGui::TextUnformatted("Pending pruning");
  if (ImGui::BeginTable("pruning_summary", 2, ImGuiTableFlags_SizingFixedFit)) {
    for (int map = 0; map < 2; ++map) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(map_names[map]);
      ImGui::TableNextColumn();
      const int count = pruning[map].count();
      ImGui::Text("%d submap%s", count, count == 1 ? "" : "s");
      if (pruning[map].has_draft()) {
        ImGui::SameLine();
        ImGui::TextDisabled("(draft)");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Only ranges added to the list are included in the merge.");
      }
    }
    ImGui::EndTable();
  }
}

void SubmapInspector::pruning_menu(int id) {
  auto& state = pruning[active_map];
  if (ImGui::MenuItem("Set prune range start")) {
    state.draft.first = id;
  } else if (ImGui::MenuItem("Set prune range end")) {
    state.draft.last = id;
  } else {
    return;
  }
  if (state.add(current(), v.unavailable_submap_mask)) pruning_changed();
}

void SubmapInspector::pruning_window() {
  if (!pruning_open) return;
  if (v.current_graph_edit_state != GraphEditState::SESSION_MERGE_PENDING || v.session_merge_in_progress) {
    pruning_open = false;
    return;
  }

  const auto display = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowPos({display.x * 0.5f, 45.0f}, ImGuiCond_FirstUseEver, {0.5f, 0.0f});
  ImGui::SetNextWindowSize({450.0f, 300.0f}, ImGuiCond_FirstUseEver);
  if (!ImGui::Begin(window_title, &pruning_open)) {
    ImGui::End();
    return;
  }

  auto& state = pruning[active_map];
  const auto& map = current();
  const auto& unavailable = v.unavailable_submap_mask;
  ImGui::PushID(active_map);
  ImGui::Text("%s    #%d - #%d", map_names[active_map], map.first, map.end - 1);
  ImGui::SetNextItemWidth(104.0f);
  ImGui::InputInt("Start", &state.draft.first);
  ImGui::SameLine();
  ImGui::SetNextItemWidth(104.0f);
  ImGui::InputInt("End", &state.draft.last);
  ImGui::SameLine();
  const bool valid = state.valid(state.draft, map, unavailable);
  ImGui::BeginDisabled(!valid);
  if (ImGui::Button("Add") && state.add(map, unavailable)) pruning_changed();
  ImGui::EndDisabled();
  if (!valid && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Choose two active endpoints on this map.");

  ImGui::TextUnformatted("Prune ranges");
  const auto& style = ImGui::GetStyle();
  const float footer = 2 * ImGui::GetFrameHeightWithSpacing();
  ImGui::BeginChild("prune_ranges", {0.0f, -footer}, true);
  if (state.ranges().empty()) ImGui::TextDisabled("Right-click a marker or timeline to set endpoints.");
  for (int i = 0; i < state.ranges().size(); ++i) {
    ImGui::PushID(i);
    auto range = state.input_range(i);
    ImGui::BeginGroup();
    if (input_endpoint("##first", range.first)) state.edit(i, range);
    ImGui::SameLine(0, style.ItemInnerSpacing.x);
    if (input_endpoint("##last", range.last)) state.edit(i, range);
    ImGui::EndGroup();
    if (ImGui::IsItemDeactivated() && state.finish_edit(i, map, unavailable)) pruning_changed();
    ImGui::SameLine();
    if (ImGui::SmallButton("Remove")) {
      state.remove(i, map, unavailable);
      pruning_changed();
      ImGui::PopID();
      break;
    }
    ImGui::PopID();
  }
  ImGui::EndChild();

  if (ImGui::Checkbox("Hide selected submaps", &hide_selected_submaps)) pruning_changed();
  ImGui::SameLine();
  ImGui::BeginDisabled(state.empty());
  if (ImGui::Button("Clear all")) {
    state = {};
    pruning_changed();
  }
  ImGui::EndDisabled();
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Clear ranges and endpoints on this map only.");
  ImGui::AlignTextToFramePadding();
  ImGui::Text("%d selected", state.count());
  ImGui::SameLine();
  const float width = ImGui::CalcTextSize("Done").x + 4 * style.FramePadding.x;
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - width));
  if (ImGui::Button("Done", {width, 0})) pruning_open = false;
  ImGui::PopID();
  ImGui::End();
}

}  // namespace glim
