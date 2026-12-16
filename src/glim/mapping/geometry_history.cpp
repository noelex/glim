#include <glim/mapping/geometry_history.hpp>

#include <algorithm>
#include <cmath>

namespace glim {
namespace {
using State = GeometryState;
struct Sample {
  int submap;
  size_t index;
  double stamp;
  State state;
};

// A phase owns [its first stamp, the next phase's first stamp). At a cut
// there is no following observation, so stop at the last retained stamp.
void append_intervals(GeometryHistory& history, const std::vector<Sample>& samples) {
  GeometryInterval* interval = nullptr;
  for (size_t i = 0; i < samples.size(); ++i) {
    const auto& s = samples[i];
    if (s.state == State::Normal) {
      interval = nullptr;
      continue;
    }
    if (!interval || (s.state == State::Insufficient) != (interval->peak == State::Insufficient)) {
      interval = &history.intervals.emplace_back();
      interval->start = s.stamp;
    }
    interval->end = i + 1 < samples.size() ? samples[i + 1].stamp : s.stamp;
    if (s.state == State::Single) interval->single_seconds += interval->end - s.stamp;
    if (s.state == State::Dual) interval->dual_seconds += interval->end - s.stamp;
    interval->peak = std::max(interval->peak, s.state);
    auto& peak = history.submap_peaks[s.submap];
    peak = std::max(peak, s.state);
    auto& runs = interval->runs;
    if (runs.empty() || runs.back().submap != s.submap || runs.back().state != s.state) {
      runs.push_back({s.submap, s.index, s.index, s.state});
    } else {
      runs.back().last = s.index;
    }
  }
}
}  // namespace

GeometryHistory analyze_geometry(const std::vector<SubMap::ConstPtr>& submaps, const std::vector<uint8_t>& pruned, const std::vector<int>& recordings) {
  GeometryHistory history;
  history.submap_peaks.resize(submaps.size(), State::Normal);
  GeometryMonitor monitor;
  std::vector<Sample> samples;
  const auto finish = [&] {
    append_intervals(history, samples);
    samples.clear();
    monitor = {};
  };

  for (int id = 0; id < submaps.size(); ++id) {
    const auto& submap = submaps[id];
    if ((id < pruned.size() && pruned[id]) || !submap || submap->frames.empty()) {
      finish();
      continue;
    }
    if (!samples.empty() && (id < recordings.size() ? recordings[id] != recordings[id - 1] : submap->session_id != submaps[id - 1]->session_id)) finish();
    for (size_t i = 0; i < submap->frames.size(); ++i) {
      const auto& frame = submap->frames[i];
      const auto* scan = frame->get_custom_data<ScanGeometry>(ScanGeometry::key);
      if (!scan || !std::isfinite(frame->stamp)) {
        finish();
        continue;
      }
      history.available = true;
      if (!samples.empty() && frame->stamp <= samples.back().stamp) finish();
      samples.push_back({id, i, frame->stamp, monitor.state()});
      for (const auto& change : monitor.update(frame->stamp, *scan)) {
        // Backdate each confirmed phase, including across submap boundaries.
        for (auto it = samples.rbegin(); it != samples.rend() && it->stamp >= change.start; ++it) it->state = change.state;
      }
    }
  }
  finish();
  return history;
}

}  // namespace glim
