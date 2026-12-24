#pragma once

#include <future>
#include <optional>
#include <string>
#include <glim/mapping/loop_detection.hpp>

namespace glim {
class AsyncGlobalMapping;

// Lifetime follows the offline UI callback. Only the immutable snapshot
// and the cancellation/progress token are shared with the worker.
class LoopPanel {
public:
  ~LoopPanel();
  void reset();
  void menu();
  void update(AsyncGlobalMapping& mapping, std::size_t revision, float min_overlap, bool busy);
  std::optional<MissingLoop> draw(bool finding_overlaps);

private:
  void invalidate();
  std::size_t missing_count() const;

  bool open = false;
  bool auto_open_pending = true;
  bool paused = false;
  bool requested = true;
  float threshold = 0;
  std::size_t generation = 0;
  double start_after = 0;
  std::string error;

  using Snapshot = std::shared_ptr<const LoopSnapshot>;
  std::shared_ptr<LoopSearch> job;
  std::future<Snapshot> pending;
  std::future<std::vector<MissingLoop>> worker;
  Snapshot snapshot;
  std::vector<MissingLoop> results;
};
}  // namespace glim
