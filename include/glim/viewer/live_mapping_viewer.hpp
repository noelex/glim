#pragma once

#include <string>
#include <glim/util/extension_module.hpp>

namespace glim {

// Optional status interface for live mapping and bag replay. Headless
// sessions do not need to link against a viewer or create a graphics context.
class LiveMappingViewer : public ExtensionModule {
public:
  enum class State { Waiting, Mapping, Saving, Saved, RecordingOnly, NoData, SaveFailed, Replay,
                     FinishingOdometry, FinishingLocal, FinishingGlobal, Ready, Optimizing };

  struct Playback {
    double elapsed = 0.0;  // Seconds in the requested bag window.
    double duration = 0.0; // Zero when the end is unknown.
    double speed = 0.0;
    bool paused = false;
  };
  virtual void set_playback(const Playback&) {}

  // The reason remains set through saving and inspection after a failure.
  virtual void set_mapping_state(State state, const std::string& reason, const std::string& save_error) = 0;
};

}  // namespace glim
