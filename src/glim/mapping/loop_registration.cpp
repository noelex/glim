#include "loop_registration.hpp"

#include <Eigen/Eigenvalues>
#include <gtsam_points/ann/kdtree.hpp>

namespace glim::loops {

Points normals(const gtsam_points::PointCloud& cloud) {
  Points result(cloud.size(), Eigen::Vector3f::Zero());
  for (size_t i = 0; i < cloud.size(); ++i) {
    if (cloud.has_normals()) {
      result[i] = cloud.normals[i].head<3>().cast<float>().normalized();
    } else if (cloud.has_covs()) {
      // Older archives only have covariances.
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig;
      eig.computeDirect(cloud.covs[i].topLeftCorner<3, 3>());
      if (eig.eigenvalues()[0] < 0.8 * eig.eigenvalues()[1]) result[i] = eig.eigenvectors().col(0).cast<float>();
    }
  }
  return result;
}

// Trimmed GICP reserves every fourth point for verification. When validating
// an existing pose, skip fitting entirely and check all points at that pose.
static Alignment evaluate(const Node& target, const Node& source, const Points& tn, const Points& sn, const Pose& initial, const LoopSearch* search) {
  const auto& a = *target.cloud;
  const auto& b = *source.cloud;
  gtsam_points::KdTree tree(a.points, a.size());
  Alignment result{initial};
  auto& T = result.transform;
  constexpr int iterations = 22;
  for (int k = search ? 0 : iterations; k <= iterations; ++k) {
    if (search && search->cancel) return {};
    const bool check = k == iterations;
    const int stride = k < 9 ? 7 : k < 16 ? 3 : 1;
    const double radius = k < 8 ? 1.2 : k < 15 ? 0.65 : check ? 0.25 : 0.35;
    const double scale = k < 8 ? 0.22 : k < 15 ? 0.10 : 0.05;
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Matrix3d support = Eigen::Matrix3d::Zero();
    int count = 0, structural = 0;
    double error = 0;
    for (size_t i = k % stride; i < b.size(); i += stride) {
      if (search && (i % 4 == 3) != check) continue;
      const Eigen::Vector3d p = T.linear() * b.points[i].head<3>();
      const Eigen::Vector4d query = (p + T.translation()).homogeneous();
      size_t j;
      double d2;
      if (!tree.knn_search(query.data(), 1, &j, &d2, radius * radius) || d2 > radius * radius) continue;
      const Eigen::Vector3d n = tn[j].cast<double>();
      const Eigen::Vector3d m = T.linear() * sn[i].cast<double>();
      if (!(std::abs(n.dot(m)) > (k < 8 ? 0.7 : 0.92))) continue;
      ++count;
      const Eigen::Vector3d r = query.head<3>() - a.points[j].head<3>();
      const double residual = n.dot(r);
      if (check) {
        error += residual * residual;
        support.noalias() += n * n.transpose();
        if (std::abs(target.pose.linear().row(2).dot(n)) < 0.75) ++structural;
        continue;
      }
      // Fuse planar covariances, with a Cauchy loss on the normal residual.
      const Eigen::Matrix3d cov = 2.0 * Eigen::Matrix3d::Identity() - 0.999 * (n * n.transpose() + m * m.transpose());
      Eigen::Matrix<double, 3, 6> J;
      J << 0, p.z(), -p.y(), 1, 0, 0, -p.z(), 0, p.x(), 0, 1, 0, p.y(), -p.x(), 0, 0, 0, 1;
      const Eigen::Matrix<double, 6, 3> W = J.transpose() * cov.inverse() / (1.0 + residual * residual / (scale * scale));
      H.noalias() += W * J;
      g.noalias() += W * r;
    }
    if (count < min_registration_inliers) return {};
    if (check) {
      const auto samples = search ? b.size() / 4 : b.size();
      result.fraction = double(count) / samples;
      result.structural_fraction = double(structural) / samples;
      result.rms = std::sqrt(error / count);
      result.conditioning = support.selfadjointView<Eigen::Lower>().eigenvalues().minCoeff() / count;
      return result;
    }
    const Eigen::Matrix<double, 6, 1> step = H.ldlt().solve(-g);
    if (!step.allFinite() || step.head<3>().norm() > 0.15 || step.tail<3>().norm() > 1.3) return {};
    T.translation() += step.tail<3>();
    const double angle = step.head<3>().norm();
    if (angle > 1e-10) T.linear() = Eigen::AngleAxisd(angle, step.head<3>() / angle) * T.linear();
    if (k >= 17 && step.norm() < 1e-4) k = iterations - 1;
  }
  return {};
}

Alignment align(const Node& target, const Node& source, const Points& tn, const Points& sn, const Pose& initial, const LoopSearch& search) {
  return evaluate(target, source, tn, sn, initial, &search);
}

Alignment check_alignment(const Node& target, const Node& source) {
  const Pose relative = target.pose.inverse() * source.pose;
  return evaluate(target, source, normals(*target.cloud), normals(*source.cloud), relative, nullptr);
}

}  // namespace glim::loops
