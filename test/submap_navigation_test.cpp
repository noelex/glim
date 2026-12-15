#include <gtest/gtest.h>
#include "submap_navigation.hpp"
#include "submap_pruning.hpp"

namespace glim::inspector {
namespace {

TEST(SubmapNavigation, ProjectionUsesMetricRadiusAndLogicalPixels) {
  Eigen::Matrix4f matrix = Eigen::Matrix4f::Identity();
  matrix(3, 2) = 1;
  Projection p{matrix, {800, 600}, 150};
  Marker marker;
  ASSERT_TRUE(p.project({0.5f, 0.5f, 1}, marker.center, &marker.radius));
  EXPECT_FLOAT_EQ(marker.center.x(), 500);
  EXPECT_FLOAT_EQ(marker.center.y(), 225);
  EXPECT_FLOAT_EQ(marker.radius, 75);
  EXPECT_TRUE(marker.hit({500, 299}));
  EXPECT_FALSE(marker.hit({500, 301}));
  EXPECT_FALSE(p.project({0, 0, -1}, marker.center));
  EXPECT_FALSE(p.project({0, 0, -3}, marker.center));
}

TEST(SubmapNavigation, TinyTargetsSupportVerticalNearMissAndStableCycling) {
  const std::vector<Marker> markers = {{7, {30, 30}, 1}, {9, {30, 30}, 1}, {100, {30, 21}, 2}};
  Candidates c;
  c.update(markers, {30, 19});
  EXPECT_EQ(c.current(), 100);
  c.cycle(1);
  EXPECT_EQ(c.current(), 7);
  c.update(markers, {30, 18});
  EXPECT_EQ(c.current(), 7);
  c.cycle(-1);
  EXPECT_EQ(c.current(), 100);
  c.update(markers, {30, 42});
  EXPECT_EQ(c.ids.size(), 2u);
  EXPECT_EQ(c.current(), 7);
  c.update(markers, {30, 43});
  EXPECT_EQ(c.current(), -1);
}

TEST(SubmapNavigation, WheelFollowsTheHoveredGroupAndKeepsTheContextTargetInSync) {
  const std::vector<Marker> markers = {{1, {10, 10}, 1}, {8, {11, 10}, 1}, {5, {50, 10}, 1}, {6, {51, 10}, 1}, {9, {90, 10}, 1}};
  Candidates hover;
  hover.update(markers, {11, 10});
  const auto selected = hover;
  ASSERT_EQ(selected.current(), 8);

  hover.update(markers, {50, 10});
  const auto next = hover.cycle_or_resume(1, selected);
  EXPECT_EQ(next.current(), 6);
  hover.update(markers, {50, 10});
  EXPECT_EQ(hover.current(), next.current());

  hover.update(markers, {90, 10});
  EXPECT_EQ(hover.cycle_or_resume(-1, selected).current(), 9);
  EXPECT_EQ(hover.current(), 9);
}

TEST(SubmapNavigation, WheelResumesSelectionOverEmptySpaceWithoutCreatingAHover) {
  Candidates selected;
  selected.update({{1, {10, 10}, 1}, {2, {10, 10}, 1}, {3, {10, 10}, 1}}, {10, 10});
  Candidates hover;
  selected = hover.cycle_or_resume(-1, selected);
  EXPECT_EQ(selected.current(), 3);
  selected = hover.cycle_or_resume(-1, selected);
  EXPECT_EQ(selected.current(), 2);
  EXPECT_EQ(hover.current(), -1);
}

TEST(SubmapNavigation, FollowRechecksHitsWithAStationaryCursorWithoutLosingTheSelectedGroup) {
  Candidates hover;
  const Eigen::Vector2f cursor(20, 20);
  hover.update({{3, cursor, 1}, {4, cursor, 1}}, cursor);
  const auto selected = hover.cycle_or_resume(1, {});
  ASSERT_EQ(hover.current(), 4);

  hover.update({{3, {110, 20}, 1}, {4, {110, 20}, 1}}, cursor);
  EXPECT_EQ(hover.current(), -1);
  EXPECT_EQ(hover.cycle_or_resume(1, selected).current(), 3);
  EXPECT_EQ(hover.current(), -1);

  hover.update({{3, cursor, 1}, {4, cursor, 1}}, cursor);
  hover.cycle(1);
  hover.update({{4, {110, 20}, 1}, {5, cursor, 1}}, cursor);
  EXPECT_EQ(hover.current(), 5);
  EXPECT_EQ(hover.ids.size(), 1u);
}

TEST(SubmapNavigation, HoverIsImmediateUnlessASubmapIsSelected) {
  Timeline m{0, 10};
  EXPECT_EQ(m.target(3), 3);
  EXPECT_EQ(m.target(4), 4);
  EXPECT_EQ(m.target(-1), -1);
  m.selected = 0;
  EXPECT_EQ(m.target(4), 0);
  EXPECT_EQ(m.target(-1), 0);
  m.selected = -1;
  EXPECT_EQ(m.target(4), 4);
}

TEST(SubmapNavigation, LargeMapPreservesGlobalIDsAndMouseAnchorOnZoom) {
  Timeline m{1000, 11000, 1600, 1000, 20};
  m.reveal(9512, true);
  EXPECT_EQ(m.at(800), 9512);
  const int before = m.at(355);
  m.zoom(10, 355);
  EXPECT_EQ(m.at(355), before);
  const float left = m.left;
  m.reveal(9513, false);
  EXPECT_FLOAT_EQ(m.left, left);
  m.reveal(10999, false);
  EXPECT_EQ(m.at(m.width - 1), 10999);
  m.pan(-1);
  EXPECT_EQ(m.at(0), 1000);
  m.zoom(0.01f, 0);
  EXPECT_FLOAT_EQ(m.pitch, 3);
}

TEST(SubmapNavigation, SkipHiddenAndPrunedSpansWithinActiveMap) {
  Timeline m{1000, 2000, 1500, 1000, 20};
  const auto visible = [](int id) { return id == 1001 || id == 1998; };
  EXPECT_EQ(m.step(-1, 1, visible), 1001);
  EXPECT_EQ(m.step(1001, 1, visible), 1998);
  EXPECT_EQ(m.step(1998, -1, visible), 1001);
  EXPECT_EQ(m.step(1998, 1, visible), -1);
  EXPECT_EQ(m.step(-1, -1, visible), 1998);
  EXPECT_EQ(m.step(1001, -1, visible), -1);
  EXPECT_EQ(m.step(1000, 1, [](int) { return false; }), -1);
}

TEST(SubmapPruning, SwitchingMapsKeepsIndependentEndpointsAndGlobalRanges) {
  const Timeline current{0, 10}, incoming{10, 20};
  PruningState a, b;
  a.draft.first = 3;
  b.draft.last = 14;
  EXPECT_FALSE(a.add(current, {}));
  EXPECT_FALSE(b.add(incoming, {}));
  EXPECT_TRUE(union_submap_ranges(a.ranges(), b.ranges()).empty());

  a.draft.last = 1;
  ASSERT_TRUE(a.add(current, {}));
  EXPECT_EQ(a.draft, (SubmapRange{-1, -1}));
  EXPECT_EQ(b.draft.last, 14);
  b.draft.first = 12;
  ASSERT_TRUE(b.add(incoming, {}));
  EXPECT_EQ(union_submap_ranges(a.ranges(), b.ranges()), (std::vector<SubmapRange>{{1, 3}, {12, 14}}));
  b = {};
  EXPECT_TRUE(b.empty());
  EXPECT_TRUE(a.contains(2));
  EXPECT_EQ(a.count(), 3);
}

TEST(SubmapPruning, RejectsBackgroundAndArchivedEndpointsAndCountsOverlapsOnce) {
  const Timeline map{3, 10};
  std::vector<uint8_t> unavailable(10);
  unavailable[6] = 1;
  PruningState state;
  for (int id : {-1, 2, 6, 10}) {
    state.draft = {id, 8};
    EXPECT_FALSE(state.add(map, unavailable));
    EXPECT_TRUE(state.ranges().empty());
  }
  state.draft = {4, 7};
  ASSERT_TRUE(state.add(map, unavailable));
  state.draft = {7, 9};
  ASSERT_TRUE(state.add(map, unavailable));
  EXPECT_EQ(state.count(), 5);
  EXPECT_FALSE(state.contains(3));
  EXPECT_TRUE(state.contains(9));
  EXPECT_FALSE(state.contains(6));
  state.edit(0, {2, 8});
  EXPECT_FALSE(state.finish_edit(0, map, unavailable));
  EXPECT_EQ(state.input_range(0), (SubmapRange{4, 7}));
  EXPECT_EQ(state.count(), 5);
  state.edit(0, {8, 7});
  ASSERT_TRUE(state.finish_edit(0, map, unavailable));
  EXPECT_EQ(state.count(), 3);
  state.remove(1, map, unavailable);
  EXPECT_EQ(state.count(), 2);
  EXPECT_FALSE(state.contains(9));
}

TEST(SubmapPruning, ShortcutsRespectMapBoundariesAndSkipArchivedEndpoints) {
  const Timeline map{10, 20};
  const auto archived = submap_ranges_to_mask({{10, 11}, {14, 14}, {18, 19}}, map.end);
  PruningState state;
  state.draft.first = 15;
  EXPECT_FALSE(state.add_shortcut({0, 12}, map, archived));
  EXPECT_FALSE(state.add_shortcut({10, 11}, map, archived));
  EXPECT_FALSE(state.add_shortcut({18, 19}, map, archived));
  EXPECT_TRUE(state.add_shortcut({10, 14}, map, archived));
  EXPECT_TRUE(state.add_shortcut({16, 19}, map, archived));
  EXPECT_EQ(state.ranges(), (std::vector<SubmapRange>{{12, 13}, {16, 17}}));
  EXPECT_FALSE(state.contains(15));
  EXPECT_TRUE(state.add_shortcut({15, 15}, map, archived));
  EXPECT_EQ(state.count(), 5);
  EXPECT_EQ(state.draft.first, 15);
}

TEST(SubmapPruning, EditingEndDoesNotChangeStartOrPreviewWhileTyping) {
  const Timeline map{0, 100};
  PruningState state;
  state.draft = {20, 29};
  ASSERT_TRUE(state.add(map, {}));
  state.edit(0, {20, 2});
  EXPECT_EQ(state.input_range(0), (SubmapRange{20, 2}));
  EXPECT_EQ(state.ranges()[0], (SubmapRange{20, 29}));
  EXPECT_EQ(state.count(), 10);
  state.edit(0, {state.input_range(0).first, 28});
  ASSERT_TRUE(state.finish_edit(0, map, {}));
  EXPECT_EQ(state.ranges()[0], (SubmapRange{20, 28}));
  EXPECT_EQ(state.count(), 9);
  EXPECT_FALSE(state.contains(2));
}

}  // namespace
}  // namespace glim::inspector
