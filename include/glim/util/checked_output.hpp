#pragma once

#include <fstream>
#include <stdexcept>
#include <string>

namespace glim {

// Closing can be the first write that reaches the filesystem for small files.
inline void close_checked(std::ofstream& out, const std::string& path) {
  try {
    out.close();
  } catch (const std::exception& e) {
    throw std::runtime_error("failed to close " + path + ": " + e.what());
  }
  if (!out) throw std::runtime_error("failed to write " + path);
}

}  // namespace glim
