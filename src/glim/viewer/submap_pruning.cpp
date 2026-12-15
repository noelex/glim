#include "submap_inspector.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <gtsam/inference/Symbol.h>
#include <glim/mapping/async_global_mapping.hpp>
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
  confirmed_pruning.clear();
  invalidate_pruning_preview();
}

void SubmapInspector::invalidate_pruning_preview() {
  // The worker owns the packaged task. Dropping its future is non-blocking
  // and prevents stale results from overwriting a newer selection or merge.
  pruning_preview = {};
  if (preview_components > 1) {
    v.orphaned_submap_mask.clear();
    v.scene_dirty = true;
  }
  preview_components = 0;
  pruning_error.clear();
}

void SubmapInspector::update_pruning_preview(AsyncGlobalMapping& mapping) {
  if (v.current_graph_edit_state != GraphEditState::IDLE || v.needs_session_merge || !pruning[0].count() ||
      pruning[0].count() >= active_submaps || preview_components || !pruning_error.empty()) return;
  if (!pruning_preview.valid()) {
    pruning_preview = mapping.preview_pruning(pruning[0].ranges());
    return;
  }
  if (pruning_preview.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  try {
    const auto connectivity = pruning_preview.get();
    preview_components = connectivity.pose_component_count;
    if (!connectivity.all_poses_reachable()) {
      v.orphaned_submap_mask.assign(v.submaps.size(), 0);
      for (const auto key : connectivity.unreachable_pose_keys) {
        v.orphaned_submap_mask.at(gtsam::Symbol(key).index()) = 1;
      }
      v.scene_dirty = true;
    }
  } catch (const std::exception& e) {
    pruning_error = e.what();
  }
}

void SubmapInspector::pruning_changed() {
  invalidate_pruning_preview();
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
    return;
  }
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Discard all pending ranges and endpoints.");
  if (v.current_graph_edit_state == GraphEditState::IDLE) {
    single_map_pruning_controls();
    return;
  }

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

void SubmapInspector::single_map_pruning_controls() {
  const auto& state = pruning[0];
  const int selected = state.count();
  const int remaining = active_submaps - selected;
  ImGui::TextUnformatted("Pending pruning");
  if (state.has_draft()) ImGui::TextDisabled("Draft endpoints will not be applied.");
  if (!selected) return;

  ImGui::Text("Selected: %d    Remaining: %d", selected, remaining);
  constexpr ImVec4 warning(1.0f, 0.4f, 0.25f, 1.0f);
  if (remaining <= 0) {
    ImGui::TextColored(warning, "Keep at least one submap.");
  } else if (preview_components > 1) {
    ImGui::TextColored(warning, "Graph splits into %zu components.", preview_components);
    ImGui::TextUnformatted("Red submaps will lose connection.");
    ImGui::TextUnformatted("Adjust ranges or add loop closures.");
  } else if (preview_components == 1) {
    ImGui::TextUnformatted("Connected");
  } else if (pruning_error.empty()) {
    ImGui::TextDisabled("Checking connectivity...");
  }
  if (!pruning_error.empty()) {
    ImGui::TextColored(warning, "Pruning failed");
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + ImGui::GetFontSize() * 20);
    ImGui::TextUnformatted(pruning_error.c_str());
    ImGui::PopTextWrapPos();
  }

  const bool ready = remaining > 0 && preview_components == 1;
  ImGui::BeginDisabled(!ready);
  if (ImGui::Button("Apply pruning")) ImGui::OpenPopup("Apply pruning?");
  ImGui::EndDisabled();
  if (ImGui::BeginPopupModal("Apply pruning?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::Text("Selected ranges: %zu", state.ranges().size());
    ImGui::Text("Submaps to prune: %d", selected);
    ImGui::Text("Remaining: %d", remaining);
    ImGui::Separator();
    ImGui::TextUnformatted("This operation cannot be undone.\nThe map on disk will not change until you save.");
    if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();
    ImGui::SameLine();
    ImGui::BeginDisabled(!ready);
    if (ImGui::Button("Apply")) {
      confirmed_pruning = prune_ranges();
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndDisabled();
    ImGui::EndPopup();
  }
}

void SubmapInspector::pruning_menu(int id) {
  auto& state = pruning[active_map];
  if (ImGui::MenuItem("Set prune range start")) {
    state.draft.first = id;
  } else if (ImGui::MenuItem("Set prune range end")) {
    state.draft.last = id;
  } else {
    ImGui::Separator();
    const auto& map = current();
    const auto& unavailable = v.unavailable_submap_mask;
    const auto active = [&](int i) { return !is_submap_pruned(unavailable, i); };
    SubmapRange range;
    if (ImGui::MenuItem("Prune this submap")) {
      range = {id, id};
    } else if (ImGui::MenuItem("Prune all before this", nullptr, false, map.step(id, -1, active) >= 0)) {
      range = {map.first, id - 1};
    } else if (ImGui::MenuItem("Prune all after this", nullptr, false, map.step(id, 1, active) >= 0)) {
      range = {id + 1, map.end - 1};
    } else {
      return;
    }
    if (state.add_shortcut(range, map, unavailable)) pruning_changed();
    return;
  }
  if (state.add(current(), v.unavailable_submap_mask)) pruning_changed();
}

void SubmapInspector::pruning_window() {
  if (!pruning_open) return;
  const auto edit = v.current_graph_edit_state.load();
  const bool single_map = offline && edit == GraphEditState::IDLE;
  if (v.session_merge_in_progress || (!single_map && edit != GraphEditState::SESSION_MERGE_PENDING)) {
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

  if (ImGui::Checkbox("Hide selected submaps", &hide_selected_submaps)) {
    invalidate_hover();
    v.scene_dirty = true;
  }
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
