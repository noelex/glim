#pragma once

#include "submap_navigation.hpp"
#include <glim/mapping/graph_metadata.hpp>

namespace glim::inspector {

// One draft and editable list per map. All endpoints use global submap IDs.
class PruningState {
public:
  SubmapRange draft{-1, -1};

  bool has_draft() const { return draft.first != -1 || draft.last != -1; }
  bool empty() const { return edits.empty() && !has_draft(); }
  const std::vector<SubmapRange>& ranges() const { return edits; }
  bool contains(int id) const { return is_submap_pruned(selected, id); }
  int count() const { return selected_count; }

  static bool valid(SubmapRange range, const Timeline& map, const std::vector<uint8_t>& unavailable) {
    return map.contains(range.first) && map.contains(range.last) && !is_submap_pruned(unavailable, range.first) && !is_submap_pruned(unavailable, range.last);
  }

  bool add(const Timeline& map, const std::vector<uint8_t>& unavailable) {
    if (!valid(draft, map, unavailable)) return false;
    if (draft.first > draft.last) std::swap(draft.first, draft.last);
    edits.push_back(draft);
    draft = {-1, -1};
    refresh(map, unavailable);
    return true;
  }

  // Shortcuts operate on the active map only. Trim archived endpoints
  // without disturbing a partially entered manual range.
  bool add_shortcut(SubmapRange range, const Timeline& map, const std::vector<uint8_t>& unavailable) {
    if (!map.contains(range.first) || !map.contains(range.last)) return false;
    while (range.first <= range.last && is_submap_pruned(unavailable, range.first)) ++range.first;
    while (range.first <= range.last && is_submap_pruned(unavailable, range.last)) --range.last;
    if (range.first > range.last) return false;
    edits.push_back(range);
    refresh(map, unavailable);
    return true;
  }

  // Keep partially typed endpoints out of the preview and the merge. Sorting
  // a range after each digit could move the endpoint the user didn't edit.
  SubmapRange input_range(int index) const { return editing == index ? input : edits[index]; }

  void edit(int index, SubmapRange range) {
    editing = index;
    input = range;
  }

  bool finish_edit(int index, const Timeline& map, const std::vector<uint8_t>& unavailable) {
    if (editing != index) return false;
    editing = -1;
    auto range = input;
    if (!valid(range, map, unavailable)) return false;
    if (range.first > range.last) std::swap(range.first, range.last);
    if (range == edits[index]) return false;
    edits[index] = range;
    refresh(map, unavailable);
    return true;
  }

  void remove(int index, const Timeline& map, const std::vector<uint8_t>& unavailable) {
    editing = -1;
    edits.erase(edits.begin() + index);
    refresh(map, unavailable);
  }

private:
  // Rebuild only on edits. The renderer and both counters share the same mask,
  // even when ranges overlap or span previously pruned submaps.
  void refresh(const Timeline& map, const std::vector<uint8_t>& unavailable) {
    selected = submap_ranges_to_mask(edits, map.end);
    selected_count = 0;
    for (int id = map.first; id < map.end; ++id) {
      if (is_submap_pruned(unavailable, id)) selected[id] = 0;
      selected_count += selected[id];
    }
  }

  int editing = -1;
  SubmapRange input{-1, -1};
  std::vector<SubmapRange> edits;
  std::vector<uint8_t> selected;
  int selected_count = 0;
};

}  // namespace glim::inspector
