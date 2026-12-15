#pragma once

#include <string>

namespace glim {

// A viewer owns one set of callbacks. Successful file operations invoke them
// synchronously so sidecar files can follow successive edits and saves.
struct OfflineMapCallbacks {
  virtual ~OfflineMapCallbacks() = default;
  virtual void on_map_loaded(const std::string& path, bool additional) = 0;
  virtual void on_map_saved(const std::string& path) = 0;
};

}  // namespace glim
