#include <glim/odometry/scan_geometry.hpp>

#include <algorithm>
#include <cmath>
#include <Eigen/Eigenvalues>
#include <glim/odometry/estimation_frame.hpp>

namespace glim {

ScanGeometry ScanGeometry::compute(const EstimationFrame& frame, const Eigen::Vector3d& down) {
  ScanGeometry result;
  result.after_empty_scan = frame.raw_frame && frame.raw_frame->after_empty_scan;
  if (!frame.frame || !frame.frame->points || !frame.frame->normals) return result;

  const Eigen::Matrix3d level = Eigen::Quaterniond::FromTwoVectors(down, -Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const Eigen::Matrix3d rotation = level * frame.T_world_sensor().linear();
  const Eigen::Vector3d origin = frame.frame_id == FrameID::IMU ? frame.T_lidar_imu.inverse().translation().eval() : Eigen::Vector3d::Zero();
  std::array<double, 21> sum{};
  for (size_t i = 0; i < frame.frame->size(); ++i) {
    const Eigen::Vector3d p = frame.frame->points[i].head<3>() - origin;
    const Eigen::Vector3d n = frame.frame->normals[i].head<3>();
    const double norm2 = n.squaredNorm();
    if (!p.allFinite() || !std::isfinite(norm2) || norm2 < 0.5) continue;
    const Eigen::Vector3d unit = n / std::sqrt(norm2);
    Eigen::Matrix<double, 6, 1> j;
    j << rotation * p.cross(unit), rotation * unit;
    int k = 0;
    for (int row = 0; row < 6; ++row) {
      for (int col = row; col < 6; ++col) sum[k++] += j[row] * j[col];
    }
  }
  std::copy(sum.begin(), sum.end(), result.upper.begin());
  return result;
}

int ScanGeometry::normal_count() const {
  // The trace of sum(n n^T) counts unit normals. Round after float storage.
  return std::lround(double(upper[15]) + upper[18] + upper[20]);
}

Eigen::Vector2d ScanGeometry::horizontal_eigenvalues() const {
  const double xx = upper[15], xy = upper[16], yy = upper[18];
  const double delta = std::hypot(xx - yy, 2 * xy);
  return Eigen::Vector2d(std::max(0.0, xx + yy - delta), xx + yy + delta) / (2.0 * std::max(1, normal_count()));
}

std::optional<Eigen::Vector2d> ScanGeometry::weak_horizontal_direction() const {
  const double xx = upper[15], xy = upper[16], yy = upper[18];
  if (xx == yy && xy == 0.) return std::nullopt;
  // The larger eigenvalue is along theta. Its perpendicular is the weak axis.
  const double theta = 0.5 * std::atan2(2. * xy, xx - yy);
  return Eigen::Vector2d(-std::sin(theta), std::cos(theta));
}

std::optional<HorizontalConstraints> HorizontalConstraints::compute(
  const ScanGeometry& scan,
  const Eigen::Matrix2d& horizontal_hessian,
  int matches,
  const Eigen::Vector3d& plane_variances) {
  const int normals = scan.normal_count();
  if (matches <= 0 || normals <= 0 || !horizontal_hessian.allFinite() || !plane_variances.allFinite() ||
      plane_variances[0] <= 0 || plane_variances[1] <= plane_variances[0] || plane_variances[1] != plane_variances[2]) {
    return std::nullopt;
  }

  // VGICP inverts the sum of two covariances. An aligned planar pair
  // contributes 1 / (2 * tangent_variance) along either tangent.
  const Eigen::Matrix2d h = (horizontal_hessian + horizontal_hessian.transpose()) * (plane_variances[1] / matches);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig;
  eig.computeDirect(h);
  if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite() || eig.eigenvalues()[0] <= 0) return std::nullopt;

  // Total strength is measured. Estimate the split from the scan's mean
  // tangent projector I - n n^T, since the solver only retains the sum.
  Eigen::Matrix2d normal;
  normal << scan.upper[15], scan.upper[16], scan.upper[16], scan.upper[18];
  const auto project = [&](int i) {
    const auto axis = eig.eigenvectors().col(i);
    const double strength = eig.eigenvalues()[i];
    const double tangent = 1.0 - axis.dot(normal * axis) / normals;
    return Axis{strength, std::clamp(tangent / strength, 0.0, 1.0)};
  };
  return HorizontalConstraints{project(1), project(0), plane_variances[1] / plane_variances[0], eig.eigenvectors().col(0)};
}

namespace {
using State = GeometryState;
constexpr double confirm = 1.0;
constexpr double recover = 0.5;

bool sustained(std::optional<double>& start, bool condition, double stamp, double duration) {
  if (!condition) start.reset();
  else if (!start) start = stamp;
  return start && stamp - *start >= duration - 1e-6;
}
}  // namespace

std::vector<GeometryMonitor::Transition> GeometryMonitor::update(double stamp, const ScanGeometry& geometry) {
  if (stamp <= last_stamp) *this = {};
  last_stamp = stamp;
  std::vector<Transition> changes;
  const auto transition = [&](State next, double start) {
    if (current == State::Normal || next == State::Insufficient) interval_start = start;
    current = next;
    phase_start = start;
    changes.push_back({next, start});
  };

  // A skipped scan interrupts evidence for both entry and recovery. Keep
  // confirmed warnings until enough observations support a change.
  const bool insufficient = geometry.normal_count() < 500;
  if (geometry.after_empty_scan || insufficient) {
    valid.reset();
    weak.reset();
    strong.reset();
    dual.reset();
    not_dual.reset();
  }
  if (insufficient) {
    if (sustained(sparse, true, stamp, confirm) && current != State::Insufficient) transition(State::Insufficient, *sparse);
    return changes;
  }

  sparse.reset();
  if (current == State::Insufficient && sustained(valid, true, stamp, recover)) transition(State::Normal, *valid);

  const auto lambda = geometry.horizontal_eigenvalues();
  const bool both = lambda.y() < 0.06;
  const bool enter = sustained(weak, both || lambda.x() < 0.10 * lambda.y(), stamp, confirm);
  const bool enter_dual = sustained(dual, both, stamp, confirm);
  const bool leave_dual = sustained(not_dual, lambda.y() > 0.09, stamp, recover);
  const bool leave = sustained(strong, lambda.y() > 0.09 && lambda.x() > 0.16 * lambda.y(), stamp, recover);

  if (current == State::Normal && enter) transition(State::Single, *weak);
  if (current == State::Single && enter_dual) transition(State::Dual, *dual);
  if (current == State::Dual && leave_dual) transition(State::Single, *not_dual);
  if (current == State::Single && leave) transition(State::Normal, *strong);
  return changes;
}
}  // namespace glim
