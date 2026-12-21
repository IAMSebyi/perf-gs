// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

#include "tracks_accel.hpp"

namespace nb = nanobind;

namespace perf_gs_sfm {

inline constexpr double kRad2Deg = 180.0 / 3.14159265358979323846;

inline Eigen::Matrix3d project_to_so3(const Eigen::Matrix3d& M) {
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
    if (R.determinant() < 0.0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1.0;
        R = U * svd.matrixV().transpose();
    }
    return R;
}

inline bool project_to_essential_manifold(const Eigen::Matrix3d& E_raw, Eigen::Matrix3d& E_out) {
    double n = E_raw.norm();
    if (!std::isfinite(n) || n <= 1e-15 || !E_raw.allFinite()) {
        return false;
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(E_raw / n, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();
    if (U.determinant() < 0.0) U.col(2) *= -1.0;
    if (V.determinant() < 0.0) V.col(2) *= -1.0;
    double s_avg = 0.5 * (svd.singularValues()(0) + svd.singularValues()(1));
    if (s_avg <= 1e-15) {
        return false;
    }
    Eigen::Matrix3d D = Eigen::Matrix3d::Zero();
    D(0, 0) = s_avg;
    D(1, 1) = s_avg;
    E_out = U * D * V.transpose();
    return true;
}

// Fast deterministic PRNG (splitmix64 + xorshift64*).
struct FastRng {
    uint64_t state;
    explicit FastRng(uint64_t seed) noexcept {
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        state = (z ^ (z >> 31)) | 1ULL;
    }
    inline uint64_t next_u64() noexcept {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 0x2545F4914F6CDD1DULL;
    }
    inline size_t uniform_idx(size_t bound) noexcept {
        return static_cast<size_t>(next_u64() % static_cast<uint64_t>(bound));
    }
};

template <size_t K>
inline void sample_unique_k(FastRng& rng, size_t n, std::array<size_t, K>& out) noexcept {
    for (size_t i = 0; i < K; ++i) {
        while (true) {
            size_t cand = rng.uniform_idx(n);
            bool dup = false;
            for (size_t j = 0; j < i; ++j) {
                if (out[j] == cand) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                out[i] = cand;
                break;
            }
        }
    }
}

inline int compute_ransac_max_trials(
    size_t n_inliers, size_t n_total, size_t sample_size, double log_one_minus_prob, int min_trials, int max_trials
) noexcept {
    if (n_inliers <= sample_size) {
        return max_trials;
    }
    double w = static_cast<double>(n_inliers) / static_cast<double>(n_total);
    double w_k = 1.0;
    for (size_t i = 0; i < sample_size; ++i) {
        w_k *= w;
    }
    if (w_k >= 0.9999999) {
        return min_trials;
    }
    if (w_k <= 1e-12) {
        return max_trials;
    }
    double trials = log_one_minus_prob / std::log1p(-w_k);
    if (!std::isfinite(trials) || trials >= static_cast<double>(max_trials)) {
        return max_trials;
    }
    return std::max(min_trials, static_cast<int>(std::ceil(trials)));
}

// ---------- 5-Point Nister/Stewenius Essential Solver ----------
namespace detail {

inline void mul11(const double a[4], const double b[4], double out[10]) noexcept {
    out[0] = a[0] * b[0];
    out[1] = a[0] * b[1] + a[1] * b[0];
    out[2] = a[1] * b[1];
    out[3] = a[0] * b[2] + a[2] * b[0];
    out[4] = a[1] * b[2] + a[2] * b[1];
    out[5] = a[2] * b[2];
    out[6] = a[0] * b[3] + a[3] * b[0];
    out[7] = a[1] * b[3] + a[3] * b[1];
    out[8] = a[2] * b[3] + a[3] * b[2];
    out[9] = a[3] * b[3];
}

inline void mul21_add(const double p2[10], const double p1[4], double out[20]) noexcept {
    static constexpr int tbl[10][4] = {
        {0, 1, 4, 10},
        {1, 2, 5, 11},
        {2, 3, 6, 12},
        {4, 5, 7, 13},
        {5, 6, 8, 14},
        {7, 8, 9, 15},
        {10, 11, 13, 16},
        {11, 12, 14, 17},
        {13, 14, 15, 18},
        {16, 17, 18, 19},
    };
    for (int i = 0; i < 10; ++i) {
        double c = p2[i];
        if (c == 0.0) continue;
        out[tbl[i][0]] += c * p1[0];
        out[tbl[i][1]] += c * p1[1];
        out[tbl[i][2]] += c * p1[2];
        out[tbl[i][3]] += c * p1[3];
    }
}

}  // namespace detail

inline int solve_five_point_essential(
    const double u1[5], const double v1[5],
    const double u2[5], const double v2[5],
    Eigen::Matrix3d out_E[10]
) {
    Eigen::Matrix<double, 9, 5> Qt;
    for (int i = 0; i < 5; ++i) {
        double x1 = u1[i], y1 = v1[i], x2 = u2[i], y2 = v2[i];
        Qt(0, i) = x2 * x1;
        Qt(1, i) = x2 * y1;
        Qt(2, i) = x2;
        Qt(3, i) = y2 * x1;
        Qt(4, i) = y2 * y1;
        Qt(5, i) = y2;
        Qt(6, i) = x1;
        Qt(7, i) = y1;
        Qt(8, i) = 1.0;
    }
    Eigen::HouseholderQR<Eigen::Matrix<double, 9, 5>> qr(Qt);
    Eigen::Matrix<double, 9, 9> Qfull = qr.householderQ();
    // Last 4 columns span right nullspace of Q (5x9).
    double E_poly[3][3][4];
    for (int b = 0; b < 4; ++b) {
        const auto col = Qfull.col(5 + b);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                E_poly[r][c][b] = col(3 * r + c);
            }
        }
    }

    double EET[3][3][10];
    for (int r = 0; r < 3; ++r) {
        for (int c = r; c < 3; ++c) {
            double acc[10] = {};
            for (int m = 0; m < 3; ++m) {
                double prod[10];
                detail::mul11(E_poly[r][m], E_poly[c][m], prod);
                for (int t = 0; t < 10; ++t) acc[t] += prod[t];
            }
            for (int t = 0; t < 10; ++t) {
                EET[r][c][t] = acc[t];
                EET[c][r][t] = acc[t];
            }
        }
    }
    double trEET[10];
    for (int t = 0; t < 10; ++t) {
        trEET[t] = EET[0][0][t] + EET[1][1][t] + EET[2][2][t];
    }

    Eigen::Matrix<double, 10, 10> A_u, A_b;
    auto fill_row = [&](int row_idx, const double eq[20]) {
        for (int j = 0; j < 10; ++j) {
            A_u(row_idx, j) = eq[j];
            A_b(row_idx, j) = eq[10 + j];
        }
    };

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double eq[20] = {};
            for (int m = 0; m < 3; ++m) {
                double lhs[10];
                if (r == m) {
                    for (int t = 0; t < 10; ++t) lhs[t] = EET[r][m][t] - 0.5 * trEET[t];
                } else {
                    for (int t = 0; t < 10; ++t) lhs[t] = EET[r][m][t];
                }
                detail::mul21_add(lhs, E_poly[m][c], eq);
            }
            fill_row(3 * r + c, eq);
        }
    }

    double c0[10], c1[10], c2[10], p_a[10], p_b[10];
    detail::mul11(E_poly[1][1], E_poly[2][2], p_a);
    detail::mul11(E_poly[1][2], E_poly[2][1], p_b);
    for (int t = 0; t < 10; ++t) c0[t] = p_a[t] - p_b[t];

    detail::mul11(E_poly[1][2], E_poly[2][0], p_a);
    detail::mul11(E_poly[1][0], E_poly[2][2], p_b);
    for (int t = 0; t < 10; ++t) c1[t] = p_a[t] - p_b[t];

    detail::mul11(E_poly[1][0], E_poly[2][1], p_a);
    detail::mul11(E_poly[1][1], E_poly[2][0], p_b);
    for (int t = 0; t < 10; ++t) c2[t] = p_a[t] - p_b[t];

    double eq_det[20] = {};
    detail::mul21_add(c0, E_poly[0][0], eq_det);
    detail::mul21_add(c1, E_poly[0][1], eq_det);
    detail::mul21_add(c2, E_poly[0][2], eq_det);
    fill_row(9, eq_det);

    Eigen::PartialPivLU<Eigen::Matrix<double, 10, 10>> lu(A_u);
    if (lu.rcond() < 1e-12) {
        return 0;
    }
    Eigen::Matrix<double, 10, 10> C = -lu.solve(A_b);
    if (!C.allFinite()) {
        return 0;
    }

    Eigen::Matrix<double, 10, 10> M = Eigen::Matrix<double, 10, 10>::Zero();
    M.topRows<6>() = C.bottomRows<6>();
    M(6, 3) = 1.0;
    M(7, 4) = 1.0;
    M(8, 5) = 1.0;
    M(9, 8) = 1.0;

    Eigen::EigenSolver<Eigen::Matrix<double, 10, 10>> es(M, true);
    if (es.info() != Eigen::Success) {
        return 0;
    }
    const auto& evals = es.eigenvalues();
    const auto& evecs = es.eigenvectors();

    Eigen::Matrix3d Bx, By, Bz, Bw;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Bx(r, c) = E_poly[r][c][0];
            By(r, c) = E_poly[r][c][1];
            Bz(r, c) = E_poly[r][c][2];
            Bw(r, c) = E_poly[r][c][3];
        }
    }

    int count = 0;
    for (int k = 0; k < 10; ++k) {
        if (std::abs(evals(k).imag()) > 1e-6) {
            continue;
        }
        double v9 = evecs(9, k).real();
        if (std::abs(v9) < 1e-12) {
            continue;
        }
        double x = evecs(6, k).real() / v9;
        double y = evecs(7, k).real() / v9;
        double z = evecs(8, k).real() / v9;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            continue;
        }
        Eigen::Matrix3d E = x * Bx + y * By + z * Bz + Bw;
        double n = E.norm();
        if (n > 1e-15 && std::isfinite(n)) {
            out_E[count++] = E / n;
        }
    }
    return count;
}

inline bool recover_pose_from_essential(
    const Eigen::Matrix3d& E_in,
    const double* u1, const double* v1,
    const double* u2, const double* v2,
    const int32_t* m1, const int32_t* m2,
    const std::vector<uint8_t>& mask,
    size_t n_matches,
    Eigen::Matrix3d& out_R,
    Eigen::Vector3d& out_t,
    std::vector<int32_t>& out_inliers_flat,
    std::vector<size_t>* out_pos = nullptr
) {
    size_t mask_cnt = 0;
    for (size_t i = 0; i < n_matches; ++i) mask_cnt += mask[i] ? 1u : 0u;
    if (mask_cnt < 8) {
        return false;
    }
    Eigen::Matrix3d E;
    if (!project_to_essential_manifold(E_in, E)) {
        return false;
    }

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(E, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d Vt = svd.matrixV().transpose();
    if (U.determinant() < 0.0) U.col(2) *= -1.0;
    if (Vt.determinant() < 0.0) Vt.row(2) *= -1.0;

    Eigen::Matrix3d W = Eigen::Matrix3d::Zero();
    W(0, 1) = -1.0; W(1, 0) = 1.0; W(2, 2) = 1.0;

    Eigen::Matrix3d R0 = project_to_so3(U * W * Vt);
    Eigen::Matrix3d R1 = project_to_so3(U * W.transpose() * Vt);
    Eigen::Vector3d t_pos = U.col(2);
    double tn = t_pos.norm();
    if (tn <= 1e-12) return false;
    t_pos /= tn;

    size_t counts[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < n_matches; ++i) {
        if (!mask[i]) continue;
        Eigen::Vector3d x1(u1[i], v1[i], 1.0);
        Eigen::Vector3d x2(u2[i], v2[i], 1.0);
        double bb = x2.squaredNorm();

        auto test_R = [&](const Eigen::Matrix3d& R, size_t& c_pos, size_t& c_neg) {
            Eigen::Vector3d a = R * x1;
            double aa = a.squaredNorm();
            double ab = -a.dot(x2);
            double det = aa * bb - ab * ab;
            if (det <= 1e-12 * aa * bb) return;
            double rhs0 = -t_pos.dot(a);
            double rhs1 = t_pos.dot(x2);
            double num_z1 = bb * rhs0 - ab * rhs1;
            double num_z2 = -ab * rhs0 + aa * rhs1;
            if (num_z1 > 0.0 && num_z2 > 0.0) ++c_pos;
            else if (num_z1 < 0.0 && num_z2 < 0.0) ++c_neg;
        };
        test_R(R0, counts[0], counts[1]);
        test_R(R1, counts[2], counts[3]);
    }

    int best_b = 0;
    for (int b = 1; b < 4; ++b) {
        if (counts[b] > counts[best_b]) best_b = b;
    }
    if (counts[best_b] < 8) {
        return false;
    }

    out_R = (best_b < 2) ? R0 : R1;
    out_t = ((best_b & 1) == 0) ? t_pos : (-t_pos);
    out_inliers_flat.clear();
    out_inliers_flat.reserve(counts[best_b] * 2);
    if (out_pos) {
        out_pos->clear();
        out_pos->reserve(counts[best_b]);
    }

    for (size_t i = 0; i < n_matches; ++i) {
        if (!mask[i]) continue;
        Eigen::Vector3d x1(u1[i], v1[i], 1.0);
        Eigen::Vector3d x2(u2[i], v2[i], 1.0);
        Eigen::Vector3d a = out_R * x1;
        double aa = a.squaredNorm();
        double bb = x2.squaredNorm();
        double ab = -a.dot(x2);
        double det = aa * bb - ab * ab;
        if (det <= 1e-12 * aa * bb) continue;
        double rhs0 = -out_t.dot(a);
        double rhs1 = out_t.dot(x2);
        double num_z1 = bb * rhs0 - ab * rhs1;
        double num_z2 = -ab * rhs0 + aa * rhs1;
        if (num_z1 > 0.0 && num_z2 > 0.0) {
            out_inliers_flat.push_back(m1[i]);
            out_inliers_flat.push_back(m2[i]);
            if (out_pos) out_pos->push_back(i);
        }
    }
    return (out_inliers_flat.size() / 2) >= 8;
}

inline size_t score_sampson_model(
    const Eigen::Matrix3d& M,
    const double* u1, const double* v1,
    const double* u2, const double* v2,
    size_t n, double thresh_sq,
    std::vector<uint8_t>& mask
) {
    size_t cnt = 0;
    const double m00 = M(0, 0), m01 = M(0, 1), m02 = M(0, 2);
    const double m10 = M(1, 0), m11 = M(1, 1), m12 = M(1, 2);
    const double m20 = M(2, 0), m21 = M(2, 1), m22 = M(2, 2);
    for (size_t i = 0; i < n; ++i) {
        double x1 = u1[i], y1 = v1[i];
        double x2 = u2[i], y2 = v2[i];
        double l2x = m00 * x1 + m01 * y1 + m02;
        double l2y = m10 * x1 + m11 * y1 + m12;
        double l2z = m20 * x1 + m21 * y1 + m22;
        double l1x = m00 * x2 + m10 * y2 + m20;
        double l1y = m01 * x2 + m11 * y2 + m21;
        double err = x2 * l2x + y2 * l2y + l2z;
        double denom = l1x * l1x + l1y * l1y + l2x * l2x + l2y * l2y;
        bool ok = (denom > 1e-15) && (err * err <= thresh_sq * denom);
        mask[i] = ok ? 1 : 0;
        cnt += ok ? 1u : 0u;
    }
    return cnt;
}

inline bool polish_eight_point(
    const double* u1, const double* v1,
    const double* u2, const double* v2,
    const std::vector<uint8_t>& mask, size_t n,
    bool project_essential,
    Eigen::Matrix3d& out_M
) {
    double cx1 = 0.0, cy1 = 0.0, cx2 = 0.0, cy2 = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        cx1 += u1[i]; cy1 += v1[i];
        cx2 += u2[i]; cy2 += v2[i];
        ++cnt;
    }
    if (cnt < 8) return false;
    double inv_c = 1.0 / static_cast<double>(cnt);
    cx1 *= inv_c; cy1 *= inv_c; cx2 *= inv_c; cy2 *= inv_c;

    double d1 = 0.0, d2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        d1 += std::hypot(u1[i] - cx1, v1[i] - cy1);
        d2 += std::hypot(u2[i] - cx2, v2[i] - cy2);
    }
    if (d1 <= 1e-12 || d2 <= 1e-12) return false;
    double s1 = std::sqrt(2.0) * static_cast<double>(cnt) / d1;
    double s2 = std::sqrt(2.0) * static_cast<double>(cnt) / d2;

    Eigen::Matrix<double, 9, 9> QtQ = Eigen::Matrix<double, 9, 9>::Zero();
    for (size_t i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        double x1 = (u1[i] - cx1) * s1, y1 = (v1[i] - cy1) * s1;
        double x2 = (u2[i] - cx2) * s2, y2 = (v2[i] - cy2) * s2;
        double q[9] = {x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1.0};
        for (int r = 0; r < 9; ++r) {
            for (int c = r; c < 9; ++c) {
                QtQ(r, c) += q[r] * q[c];
            }
        }
    }
    for (int r = 1; r < 9; ++r) {
        for (int c = 0; c < r; ++c) QtQ(r, c) = QtQ(c, r);
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 9, 9>> es(QtQ);
    if (es.info() != Eigen::Success) return false;
    const auto& v0 = es.eigenvectors().col(0);
    Eigen::Matrix3d M_n;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            M_n(r, c) = v0(3 * r + c);

    Eigen::Matrix3d T1 = Eigen::Matrix3d::Identity();
    T1(0, 0) = s1; T1(1, 1) = s1; T1(0, 2) = -s1 * cx1; T1(1, 2) = -s1 * cy1;
    Eigen::Matrix3d T2 = Eigen::Matrix3d::Identity();
    T2(0, 0) = s2; T2(1, 1) = s2; T2(0, 2) = -s2 * cx2; T2(1, 2) = -s2 * cy2;

    Eigen::Matrix3d M_raw = T2.transpose() * M_n * T1;
    if (project_essential) {
        return project_to_essential_manifold(M_raw, out_M);
    }
    // Project Fundamental matrix to rank 2.
    double fn = M_raw.norm();
    if (fn <= 1e-15 || !M_raw.allFinite()) return false;
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(M_raw / fn, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Vector3d s = svd.singularValues();
    Eigen::Matrix3d D = Eigen::Matrix3d::Zero();
    D(0, 0) = s(0); D(1, 1) = s(1);
    out_M = svd.matrixU() * D * svd.matrixV().transpose();
    double on = out_M.norm();
    if (on <= 1e-15) return false;
    out_M /= on;
    return true;
}

inline bool estimate_essential_ransac(
    const double* u1, const double* v1,
    const double* u2, const double* v2,
    size_t n, double thresh_norm, uint64_t seed,
    Eigen::Matrix3d& best_E,
    std::vector<uint8_t>& best_mask,
    size_t& best_cnt
) {
    best_cnt = 0;
    best_mask.assign(n, 0);
    if (n < 8) return false;

    const double thresh_sq = thresh_norm * thresh_norm;
    const double log_1mp = std::log(1.0 - 0.999);
    FastRng rng(seed);
    std::vector<uint8_t> cur_mask(n);
    std::vector<uint8_t> lo_mask(n);
    std::array<size_t, 5> samp{};
    double su1[5], sv1[5], su2[5], sv2[5];
    Eigen::Matrix3d cands[10];

    int max_trials = 500;
    for (int trial = 0; trial < max_trials; ++trial) {
        sample_unique_k<5>(rng, n, samp);
        for (int i = 0; i < 5; ++i) {
            su1[i] = u1[samp[i]]; sv1[i] = v1[samp[i]];
            su2[i] = u2[samp[i]]; sv2[i] = v2[samp[i]];
        }
        int nc = solve_five_point_essential(su1, sv1, su2, sv2, cands);
        for (int c = 0; c < nc; ++c) {
            size_t cnt = score_sampson_model(cands[c], u1, v1, u2, v2, n, thresh_sq, cur_mask);
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_E = cands[c];
                best_mask.swap(cur_mask);
                max_trials = compute_ransac_max_trials(best_cnt, n, 5, log_1mp, 20, 500);
            }
        }
    }
    if (best_cnt >= 16) {
        Eigen::Matrix3d lo_E;
        if (polish_eight_point(u1, v1, u2, v2, best_mask, n, true, lo_E)) {
            size_t lo_cnt = score_sampson_model(lo_E, u1, v1, u2, v2, n, thresh_sq, lo_mask);
            if (lo_cnt >= best_cnt) {
                best_cnt = lo_cnt;
                best_E = lo_E;
                best_mask.swap(lo_mask);
            }
        }
    }
    if (best_cnt >= 8) {
        Eigen::Matrix3d proj;
        if (project_to_essential_manifold(best_E, proj)) {
            best_E = proj;
            return true;
        }
    }
    return false;
}

// ---------- 7-Point Fundamental RANSAC Solver ----------
inline int solve_seven_point_fundamental(
    const double u1[7], const double v1[7],
    const double u2[7], const double v2[7],
    Eigen::Matrix3d out_F[3]
) {
    // Normalize 7 points in each view for conditioning.
    double cx1 = 0.0, cy1 = 0.0, cx2 = 0.0, cy2 = 0.0;
    for (int i = 0; i < 7; ++i) {
        cx1 += u1[i]; cy1 += v1[i];
        cx2 += u2[i]; cy2 += v2[i];
    }
    cx1 /= 7.0; cy1 /= 7.0; cx2 /= 7.0; cy2 /= 7.0;
    double d1 = 0.0, d2 = 0.0;
    for (int i = 0; i < 7; ++i) {
        d1 += std::hypot(u1[i] - cx1, v1[i] - cy1);
        d2 += std::hypot(u2[i] - cx2, v2[i] - cy2);
    }
    if (d1 <= 1e-12 || d2 <= 1e-12) return 0;
    double s1 = std::sqrt(2.0) * 7.0 / d1;
    double s2 = std::sqrt(2.0) * 7.0 / d2;

    Eigen::Matrix<double, 9, 7> Qt;
    for (int i = 0; i < 7; ++i) {
        double x1 = (u1[i] - cx1) * s1, y1 = (v1[i] - cy1) * s1;
        double x2 = (u2[i] - cx2) * s2, y2 = (v2[i] - cy2) * s2;
        Qt(0, i) = x2 * x1; Qt(1, i) = x2 * y1; Qt(2, i) = x2;
        Qt(3, i) = y2 * x1; Qt(4, i) = y2 * y1; Qt(5, i) = y2;
        Qt(6, i) = x1;      Qt(7, i) = y1;      Qt(8, i) = 1.0;
    }
    Eigen::HouseholderQR<Eigen::Matrix<double, 9, 7>> qr(Qt);
    Eigen::Matrix<double, 9, 9> Qfull = qr.householderQ();
    Eigen::Matrix3d F1, F2;
    const auto c7 = Qfull.col(7);
    const auto c8 = Qfull.col(8);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            F1(r, c) = c7(3 * r + c);
            F2(r, c) = c8(3 * r + c);
        }
    }

    // Evaluate cubic polynomial p(a) = det(a*F1 + F2) = c3*a^3 + c2*a^2 + c1*a + c0
    // using 4 point evaluations at a = 0, 1, -1, 2 (exact Lagrange interpolation).
    double f0 = F2.determinant();
    double fp1 = (F1 + F2).determinant();
    double fm1 = (-F1 + F2).determinant();
    double f2 = (2.0 * F1 + F2).determinant();

    double c0 = f0;
    double c2 = 0.5 * (fp1 + fm1) - f0;
    double d_odd = 0.5 * (fp1 - fm1);  // c3 + c1
    double c3 = ((f2 - f0 - 4.0 * c2) - 2.0 * d_odd) / 6.0;
    double c1 = d_odd - c3;

    // Also test a=inf root (if |c3| tiny, F1 itself has det ~ 0).
    double roots[3];
    int n_roots = 0;
    if (std::abs(c3) > 1e-12) {
        // Companion matrix 3x3 for cubic a^3 + (c2/c3) a^2 + (c1/c3) a + (c0/c3) = 0
        Eigen::Matrix3d comp = Eigen::Matrix3d::Zero();
        comp(0, 0) = -c2 / c3; comp(0, 1) = -c1 / c3; comp(0, 2) = -c0 / c3;
        comp(1, 0) = 1.0; comp(2, 1) = 1.0;
        Eigen::EigenSolver<Eigen::Matrix3d> es(comp, false);
        if (es.info() == Eigen::Success) {
            for (int i = 0; i < 3; ++i) {
                if (std::abs(es.eigenvalues()(i).imag()) < 1e-7) {
                    roots[n_roots++] = es.eigenvalues()(i).real();
                }
            }
        }
    } else if (std::abs(c2) > 1e-12) {
        double disc = c1 * c1 - 4.0 * c2 * c0;
        if (disc >= 0.0) {
            double sd = std::sqrt(disc);
            roots[n_roots++] = (-c1 + sd) / (2.0 * c2);
            if (sd > 1e-12) roots[n_roots++] = (-c1 - sd) / (2.0 * c2);
        }
    } else if (std::abs(c1) > 1e-12) {
        roots[n_roots++] = -c0 / c1;
    }

    Eigen::Matrix3d T1 = Eigen::Matrix3d::Identity();
    T1(0, 0) = s1; T1(1, 1) = s1; T1(0, 2) = -s1 * cx1; T1(1, 2) = -s1 * cy1;
    Eigen::Matrix3d T2 = Eigen::Matrix3d::Identity();
    T2(0, 0) = s2; T2(1, 1) = s2; T2(0, 2) = -s2 * cx2; T2(1, 2) = -s2 * cy2;

    int count = 0;
    for (int i = 0; i < n_roots; ++i) {
        Eigen::Matrix3d F = T2.transpose() * (roots[i] * F1 + F2) * T1;
        double fn = F.norm();
        if (fn > 1e-15 && std::isfinite(fn)) {
            out_F[count++] = F / fn;
        }
    }
    if (std::abs(c3) <= 1e-9) {
        Eigen::Matrix3d F = T2.transpose() * F1 * T1;
        double fn = F.norm();
        if (fn > 1e-15 && std::isfinite(fn) && count < 3) {
            out_F[count++] = F / fn;
        }
    }
    return count;
}

inline bool estimate_fundamental_ransac(
    const double* u1, const double* v1,
    const double* u2, const double* v2,
    size_t n, double thresh_px, uint64_t seed,
    Eigen::Matrix3d& best_F,
    std::vector<uint8_t>& best_mask,
    size_t& best_cnt
) {
    best_cnt = 0;
    best_mask.assign(n, 0);
    if (n < 8) return false;

    const double thresh_sq = thresh_px * thresh_px;
    const double log_1mp = std::log(1.0 - 0.99);
    FastRng rng(seed);
    std::vector<uint8_t> cur_mask(n);
    std::vector<uint8_t> lo_mask(n);
    std::array<size_t, 7> samp{};
    double su1[7], sv1[7], su2[7], sv2[7];
    Eigen::Matrix3d cands[3];

    int max_trials = 500;
    for (int trial = 0; trial < max_trials; ++trial) {
        sample_unique_k<7>(rng, n, samp);
        for (int i = 0; i < 7; ++i) {
            su1[i] = u1[samp[i]]; sv1[i] = v1[samp[i]];
            su2[i] = u2[samp[i]]; sv2[i] = v2[samp[i]];
        }
        int nc = solve_seven_point_fundamental(su1, sv1, su2, sv2, cands);
        for (int c = 0; c < nc; ++c) {
            size_t cnt = score_sampson_model(cands[c], u1, v1, u2, v2, n, thresh_sq, cur_mask);
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_F = cands[c];
                best_mask.swap(cur_mask);
                max_trials = compute_ransac_max_trials(best_cnt, n, 7, log_1mp, 20, 500);
            }
        }
    }
    if (best_cnt >= 16) {
        Eigen::Matrix3d lo_F;
        if (polish_eight_point(u1, v1, u2, v2, best_mask, n, false, lo_F)) {
            size_t lo_cnt = score_sampson_model(lo_F, u1, v1, u2, v2, n, thresh_sq, lo_mask);
            if (lo_cnt >= best_cnt) {
                best_cnt = lo_cnt;
                best_F = lo_F;
                best_mask.swap(lo_mask);
            }
        }
    }
    return best_cnt >= 8;
}

// ---------- 4-Point DLT Homography RANSAC + Faugeras Decomposition ----------
inline bool solve_four_point_homography(
    const double u1[4], const double v1[4],
    const double u2[4], const double v2[4],
    Eigen::Matrix3d& out_H
) {
    // Reject collinear 3-point subsets quickly via 2D triangle area.
    auto area2 = [](double ax, double ay, double bx, double by, double cx, double cy) noexcept {
        return std::abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax));
    };
    if (area2(u1[0], v1[0], u1[1], v1[1], u1[2], v1[2]) < 1e-10 ||
        area2(u1[0], v1[0], u1[1], v1[1], u1[3], v1[3]) < 1e-10 ||
        area2(u1[0], v1[0], u1[2], v1[2], u1[3], v1[3]) < 1e-10 ||
        area2(u1[1], v1[1], u1[2], v1[2], u1[3], v1[3]) < 1e-10) {
        return false;
    }

    double cx1 = 0.25 * (u1[0] + u1[1] + u1[2] + u1[3]);
    double cy1 = 0.25 * (v1[0] + v1[1] + v1[2] + v1[3]);
    double cx2 = 0.25 * (u2[0] + u2[1] + u2[2] + u2[3]);
    double cy2 = 0.25 * (v2[0] + v2[1] + v2[2] + v2[3]);
    double d1 = 0.0, d2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        d1 += std::hypot(u1[i] - cx1, v1[i] - cy1);
        d2 += std::hypot(u2[i] - cx2, v2[i] - cy2);
    }
    if (d1 <= 1e-12 || d2 <= 1e-12) return false;
    double s1 = std::sqrt(2.0) * 4.0 / d1;
    double s2 = std::sqrt(2.0) * 4.0 / d2;

    Eigen::Matrix<double, 8, 9> A = Eigen::Matrix<double, 8, 9>::Zero();
    for (int i = 0; i < 4; ++i) {
        double x1 = (u1[i] - cx1) * s1, y1 = (v1[i] - cy1) * s1;
        double x2 = (u2[i] - cx2) * s2, y2 = (v2[i] - cy2) * s2;
        A(2 * i, 0) = -x1; A(2 * i, 1) = -y1; A(2 * i, 2) = -1.0;
        A(2 * i, 6) = x2 * x1; A(2 * i, 7) = x2 * y1; A(2 * i, 8) = x2;
        A(2 * i + 1, 3) = -x1; A(2 * i + 1, 4) = -y1; A(2 * i + 1, 5) = -1.0;
        A(2 * i + 1, 6) = y2 * x1; A(2 * i + 1, 7) = y2 * y1; A(2 * i + 1, 8) = y2;
    }
    Eigen::JacobiSVD<Eigen::Matrix<double, 8, 9>> svd(A, Eigen::ComputeFullV);
    const auto h_col = svd.matrixV().col(8);
    Eigen::Matrix3d H_n;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            H_n(r, c) = h_col(3 * r + c);

    Eigen::Matrix3d T1 = Eigen::Matrix3d::Identity();
    T1(0, 0) = s1; T1(1, 1) = s1; T1(0, 2) = -s1 * cx1; T1(1, 2) = -s1 * cy1;
    Eigen::Matrix3d T2_inv = Eigen::Matrix3d::Identity();
    T2_inv(0, 0) = 1.0 / s2; T2_inv(1, 1) = 1.0 / s2; T2_inv(0, 2) = cx2; T2_inv(1, 2) = cy2;

    out_H = T2_inv * H_n * T1;
    double hn = out_H.norm();
    if (hn <= 1e-15 || !out_H.allFinite()) return false;
    out_H /= hn;
    return true;
}

inline size_t score_homography(
    const Eigen::Matrix3d& H,
    const double* u1, const double* v1,
    const double* u2, const double* v2,
    size_t n, double thresh_sq,
    std::vector<uint8_t>& mask
) {
    size_t cnt = 0;
    const double h00 = H(0, 0), h01 = H(0, 1), h02 = H(0, 2);
    const double h10 = H(1, 0), h11 = H(1, 1), h12 = H(1, 2);
    const double h20 = H(2, 0), h21 = H(2, 1), h22 = H(2, 2);
    for (size_t i = 0; i < n; ++i) {
        double x1 = u1[i], y1 = v1[i];
        double wz = h20 * x1 + h21 * y1 + h22;
        if (std::abs(wz) < 1e-12) {
            mask[i] = 0;
            continue;
        }
        double inv_z = 1.0 / wz;
        double px = (h00 * x1 + h01 * y1 + h02) * inv_z - u2[i];
        double py = (h10 * x1 + h11 * y1 + h12) * inv_z - v2[i];
        bool ok = (px * px + py * py) <= thresh_sq;
        mask[i] = ok ? 1 : 0;
        cnt += ok ? 1u : 0u;
    }
    return cnt;
}

inline bool polish_homography(
    const double* u1, const double* v1,
    const double* u2, const double* v2,
    const std::vector<uint8_t>& mask, size_t n,
    Eigen::Matrix3d& out_H
) {
    double cx1 = 0.0, cy1 = 0.0, cx2 = 0.0, cy2 = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        cx1 += u1[i]; cy1 += v1[i];
        cx2 += u2[i]; cy2 += v2[i];
        ++cnt;
    }
    if (cnt < 8) return false;
    double inv_c = 1.0 / static_cast<double>(cnt);
    cx1 *= inv_c; cy1 *= inv_c; cx2 *= inv_c; cy2 *= inv_c;
    double d1 = 0.0, d2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        d1 += std::hypot(u1[i] - cx1, v1[i] - cy1);
        d2 += std::hypot(u2[i] - cx2, v2[i] - cy2);
    }
    if (d1 <= 1e-12 || d2 <= 1e-12) return false;
    double s1 = std::sqrt(2.0) * static_cast<double>(cnt) / d1;
    double s2 = std::sqrt(2.0) * static_cast<double>(cnt) / d2;

    Eigen::Matrix<double, 9, 9> AtA = Eigen::Matrix<double, 9, 9>::Zero();
    for (size_t i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        double x1 = (u1[i] - cx1) * s1, y1 = (v1[i] - cy1) * s1;
        double x2 = (u2[i] - cx2) * s2, y2 = (v2[i] - cy2) * s2;
        double r0[9] = {-x1, -y1, -1.0, 0.0, 0.0, 0.0, x2 * x1, x2 * y1, x2};
        double r1[9] = {0.0, 0.0, 0.0, -x1, -y1, -1.0, y2 * x1, y2 * y1, y2};
        for (int a = 0; a < 9; ++a) {
            for (int b = a; b < 9; ++b) {
                AtA(a, b) += r0[a] * r0[b] + r1[a] * r1[b];
            }
        }
    }
    for (int a = 1; a < 9; ++a)
        for (int b = 0; b < a; ++b) AtA(a, b) = AtA(b, a);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 9, 9>> es(AtA);
    if (es.info() != Eigen::Success) return false;
    const auto h_col = es.eigenvectors().col(0);
    Eigen::Matrix3d H_n;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            H_n(r, c) = h_col(3 * r + c);

    Eigen::Matrix3d T1 = Eigen::Matrix3d::Identity();
    T1(0, 0) = s1; T1(1, 1) = s1; T1(0, 2) = -s1 * cx1; T1(1, 2) = -s1 * cy1;
    Eigen::Matrix3d T2_inv = Eigen::Matrix3d::Identity();
    T2_inv(0, 0) = 1.0 / s2; T2_inv(1, 1) = 1.0 / s2; T2_inv(0, 2) = cx2; T2_inv(1, 2) = cy2;
    out_H = T2_inv * H_n * T1;
    double hn = out_H.norm();
    if (hn <= 1e-15 || !out_H.allFinite()) return false;
    out_H /= hn;
    return true;
}

inline int decompose_homography(
    const Eigen::Matrix3d& H_raw,
    Eigen::Matrix3d out_R[4],
    Eigen::Vector3d out_t[4],
    Eigen::Vector3d out_n[4]
) {
    if (!H_raw.allFinite()) return 0;
    double det = H_raw.determinant();
    if (std::abs(det) < 1e-12) return 0;
    // Flip sign so det(H) > 0, matching physical visibility on same side of plane (1 + n^T R^T t > 0).
    Eigen::Matrix3d H_pos = (det < 0.0) ? (-H_raw) : H_raw;
    Eigen::JacobiSVD<Eigen::Matrix3d> svd_h(H_pos);
    double s2 = svd_h.singularValues()(1);
    if (s2 <= 1e-12) return 0;
    Eigen::Matrix3d H = H_pos / s2;

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(H.transpose() * H);
    if (es.info() != Eigen::Success) return 0;
    // Eigen returns ascending eigenvalues: eig[0] <= eig[1] <= eig[2].
    const auto evals = es.eigenvalues();
    const auto evecs = es.eigenvectors();
    double e1 = evals(2), e3 = evals(0);
    double d1 = std::max(0.0, e1 - 1.0);
    double d3 = std::max(0.0, 1.0 - e3);

    if (d1 < 1e-10 && d3 < 1e-10) {
        // Pure rotation branch (sigma_1 ~ sigma_2 ~ sigma_3).
        out_R[0] = project_to_so3(H);
        out_t[0].setZero();
        out_n[0] = Eigen::Vector3d(0.0, 0.0, 1.0);
        return 1;
    }

    Eigen::Vector3d v1 = evecs.col(2);
    Eigen::Vector3d v2 = evecs.col(1);
    Eigen::Vector3d v3 = evecs.col(0);
    if (v1.cross(v2).dot(v3) < 0.0) v3 = -v3;

    double sd1 = std::sqrt(d1);
    double sd3 = std::sqrt(d3);
    Eigen::Vector3d n_base[2] = {
        (sd1 * v1 - sd3 * v3).normalized(),
        (sd1 * v1 + sd3 * v3).normalized(),
    };

    int cnt = 0;
    for (int i = 0; i < 2; ++i) {
        Eigen::Vector3d n = n_base[i];
        Eigen::Vector3d ea = v2;
        Eigen::Vector3d eb = ea.cross(n).normalized();
        Eigen::Matrix3d B_in;
        B_in.col(0) = ea; B_in.col(1) = eb; B_in.col(2) = ea.cross(eb);

        Eigen::Vector3d r0 = H * ea;
        Eigen::Vector3d r1 = H * eb;
        Eigen::Matrix3d B_out;
        B_out.col(0) = r0; B_out.col(1) = r1; B_out.col(2) = r0.cross(r1);
        Eigen::Matrix3d R = project_to_so3(B_out * B_in.transpose());
        Eigen::Vector3d t = (H - R) * n;

        out_R[cnt] = R; out_t[cnt] = t; out_n[cnt] = n;
        ++cnt;
        out_R[cnt] = R; out_t[cnt] = -t; out_n[cnt] = -n;
        ++cnt;
    }
    return cnt;
}

inline bool recover_homography_pose_single(
    const double* u1, const double* v1,
    const double* u2, const double* v2,
    const int32_t* m1, const int32_t* m2,
    size_t n, double thresh_norm, uint64_t seed,
    Eigen::Matrix3d& out_R,
    Eigen::Vector3d& out_t,
    bool& out_has_t,
    bool& out_is_pure_rot,
    Eigen::Matrix3d& out_H,
    std::vector<int32_t>& out_inliers_flat
) {
    out_has_t = false;
    out_is_pure_rot = false;
    if (n < 8) return false;

    const double thresh_sq = thresh_norm * thresh_norm;
    const double log_1mp = std::log(1.0 - 0.999);
    FastRng rng(seed ^ 0xA5A55A5AULL);
    std::vector<uint8_t> best_mask(n, 0);
    std::vector<uint8_t> cur_mask(n);
    std::vector<uint8_t> lo_mask(n);
    size_t best_cnt = 0;
    Eigen::Matrix3d best_H;
    std::array<size_t, 4> samp{};
    double su1[4], sv1[4], su2[4], sv2[4];

    int max_trials = 400;
    for (int trial = 0; trial < max_trials; ++trial) {
        sample_unique_k<4>(rng, n, samp);
        for (int i = 0; i < 4; ++i) {
            su1[i] = u1[samp[i]]; sv1[i] = v1[samp[i]];
            su2[i] = u2[samp[i]]; sv2[i] = v2[samp[i]];
        }
        Eigen::Matrix3d H;
        if (!solve_four_point_homography(su1, sv1, su2, sv2, H)) continue;
        size_t cnt = score_homography(H, u1, v1, u2, v2, n, thresh_sq, cur_mask);
        if (cnt > best_cnt) {
            best_cnt = cnt;
            best_H = H;
            best_mask.swap(cur_mask);
            max_trials = compute_ransac_max_trials(best_cnt, n, 4, log_1mp, 20, 400);
        }
    }
    if (best_cnt >= 12) {
        Eigen::Matrix3d lo_H;
        if (polish_homography(u1, v1, u2, v2, best_mask, n, lo_H)) {
            size_t lo_cnt = score_homography(lo_H, u1, v1, u2, v2, n, thresh_sq, lo_mask);
            if (lo_cnt >= best_cnt) {
                best_cnt = lo_cnt;
                best_H = lo_H;
                best_mask.swap(lo_mask);
            }
        }
    }
    if (best_cnt < 8) return false;
    out_H = best_H;

    // Collect homography inliers.
    std::vector<size_t> inl_idx;
    inl_idx.reserve(best_cnt);
    for (size_t i = 0; i < n; ++i) {
        if (best_mask[i]) inl_idx.push_back(i);
    }
    size_t n_inl = inl_idx.size();
    if (n_inl < 8) return false;

    Eigen::Matrix3d R_decomps[4];
    Eigen::Vector3d t_decomps[4], n_decomps[4];
    int n_sols = decompose_homography(best_H, R_decomps, t_decomps, n_decomps);
    if (n_sols == 0) return false;

    // 1. Check for pure rotation (tiny translation or orthogonal Procrustes R_svd).
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    std::vector<Eigen::Vector3d> b1_u(n_inl);
    for (size_t k = 0; k < n_inl; ++k) {
        size_t idx = inl_idx[k];
        Eigen::Vector3d a(u1[idx], v1[idx], 1.0);
        Eigen::Vector3d b(u2[idx], v2[idx], 1.0);
        a.normalize();
        b.normalize();
        b1_u[k] = a;
        cov += b * a.transpose();
    }
    Eigen::Matrix3d r_svd = project_to_so3(cov);

    const double tol_rot_sq = (1.5 * thresh_norm) * (1.5 * thresh_norm);
    Eigen::Matrix3d best_rot_r = Eigen::Matrix3d::Identity();
    size_t best_rot_cnt = 0;
    std::vector<size_t> best_rot_idx;

    auto eval_pure_rot = [&](const Eigen::Matrix3d& R_cand) {
        std::vector<size_t> ok_idx;
        ok_idx.reserve(n_inl);
        for (size_t k = 0; k < n_inl; ++k) {
            size_t idx = inl_idx[k];
            double x1 = u1[idx], y1 = v1[idx];
            double pz = R_cand(2, 0) * x1 + R_cand(2, 1) * y1 + R_cand(2, 2);
            if (pz <= 1e-4) continue;
            double inv_z = 1.0 / pz;
            double dx = (R_cand(0, 0) * x1 + R_cand(0, 1) * y1 + R_cand(0, 2)) * inv_z - u2[idx];
            double dy = (R_cand(1, 0) * x1 + R_cand(1, 1) * y1 + R_cand(1, 2)) * inv_z - v2[idx];
            if (dx * dx + dy * dy <= tol_rot_sq) {
                ok_idx.push_back(idx);
            }
        }
        if (ok_idx.size() > best_rot_cnt) {
            best_rot_cnt = ok_idx.size();
            best_rot_r = R_cand;
            best_rot_idx.swap(ok_idx);
        }
    };

    eval_pure_rot(r_svd);
    for (int s = 0; s < n_sols; ++s) {
        if (t_decomps[s].norm() < 0.05) {
            eval_pure_rot(R_decomps[s]);
        }
    }
    if (best_rot_cnt >= std::max<size_t>(8, static_cast<size_t>(0.8 * static_cast<double>(n_inl)))) {
        out_R = best_rot_r;
        out_is_pure_rot = true;
        out_has_t = false;
        out_inliers_flat.clear();
        out_inliers_flat.reserve(best_rot_cnt * 2);
        for (size_t idx : best_rot_idx) {
            out_inliers_flat.push_back(m1[idx]);
            out_inliers_flat.push_back(m2[idx]);
        }
        return true;
    }

    // 2. Evaluate planar baseline candidates with strict dual-view cheirality.
    struct Cand {
        size_t cnt;
        double mean_vis;
        double neg_err;
        Eigen::Matrix3d R;
        Eigen::Vector3d t;
        std::vector<size_t> idx;
    };
    std::vector<Cand> cands;
    for (int s = 0; s < n_sols; ++s) {
        double t_len = t_decomps[s].norm();
        double n_len = n_decomps[s].norm();
        if (t_len < 1e-6 || n_len < 0.5) continue;
        Eigen::Vector3d n_unit = n_decomps[s] / n_len;
        Eigen::Vector3d t_unit = t_decomps[s] / t_len;
        const Eigen::Matrix3d& R_so3 = R_decomps[s];

        std::vector<size_t> ok_idx;
        double vis_sum = 0.0, err_sum = 0.0;
        for (size_t k = 0; k < n_inl; ++k) {
            size_t idx = inl_idx[k];
            Eigen::Vector3d b1(u1[idx], v1[idx], 1.0);
            double ndb = n_unit.dot(b1);
            if (ndb <= 1e-4) continue;
            Eigen::Vector3d x1_s = b1 / ndb;
            Eigen::Vector3d x2_s = R_so3 * x1_s + t_decomps[s];
            if (x2_s(2) <= 1e-4) continue;
            double err = std::hypot(x2_s(0) / x2_s(2) - u2[idx], x2_s(1) / x2_s(2) - v2[idx]);
            if (std::isfinite(err) && err <= 1.5 * thresh_norm) {
                ok_idx.push_back(idx);
                vis_sum += b1_u[k].dot(n_unit);
                err_sum += err;
            }
        }
        if (ok_idx.size() < 8) continue;
        double mean_vis = vis_sum / static_cast<double>(ok_idx.size());
        double neg_err = -(err_sum / static_cast<double>(ok_idx.size()));

        bool dup = false;
        for (const auto& prev : cands) {
            double cos_r = std::min(1.0, std::max(-1.0, 0.5 * ((R_so3.transpose() * prev.R).trace() - 1.0)));
            double deg = std::acos(cos_r) * kRad2Deg;
            if (deg < 0.5 && t_unit.dot(prev.t) > 0.999) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            cands.push_back(Cand{ok_idx.size(), mean_vis, neg_err, R_so3, t_unit, std::move(ok_idx)});
        }
    }
    if (cands.empty()) return false;

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.cnt != b.cnt) return a.cnt > b.cnt;
        if (a.mean_vis != b.mean_vis) return a.mean_vis > b.mean_vis;
        return a.neg_err > b.neg_err;
    });
    if (cands.size() >= 2) {
        const auto& b0 = cands[0];
        const auto& b1 = cands[1];
        double cos_r = std::min(1.0, std::max(-1.0, 0.5 * ((b0.R.transpose() * b1.R).trace() - 1.0)));
        double deg = std::acos(cos_r) * kRad2Deg;
        if (deg > 3.0 &&
            b1.cnt >= static_cast<size_t>(0.95 * static_cast<double>(b0.cnt)) &&
            std::abs(b0.mean_vis - b1.mean_vis) < 0.02) {
            return false;
        }
    }
    out_R = cands[0].R;
    out_t = cands[0].t;
    out_has_t = true;
    out_is_pure_rot = false;
    out_inliers_flat.clear();
    out_inliers_flat.reserve(cands[0].idx.size() * 2);
    for (size_t idx : cands[0].idx) {
        out_inliers_flat.push_back(m1[idx]);
        out_inliers_flat.push_back(m2[idx]);
    }
    return true;
}

inline bool looks_like_pure_rotation_inline(
    const double* u1, const double* v1,
    const double* u2, const double* v2,
    const int32_t* inl_idx_pairs, size_t n_inl,
    const std::vector<size_t>& matching_positions,
    const Eigen::Matrix3d& r_est,
    double thresh_norm
) {
    (void)inl_idx_pairs;
    const size_t n = matching_positions.size();
    if (n < 8) return true;

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    std::vector<double> b1u(n * 3), b2u(n * 3);
    for (size_t k = 0; k < n; ++k) {
        size_t i = matching_positions[k];
        double x1 = u1[i], y1 = v1[i];
        double n1 = 1.0 / std::sqrt(x1 * x1 + y1 * y1 + 1.0);
        double bx1 = x1 * n1, by1 = y1 * n1, bz1 = n1;

        double x2 = u2[i], y2 = v2[i];
        double n2 = 1.0 / std::sqrt(x2 * x2 + y2 * y2 + 1.0);
        double bx2 = x2 * n2, by2 = y2 * n2, bz2 = n2;

        b1u[3 * k] = bx1; b1u[3 * k + 1] = by1; b1u[3 * k + 2] = bz1;
        b2u[3 * k] = bx2; b2u[3 * k + 1] = by2; b2u[3 * k + 2] = bz2;

        cov(0, 0) += bx2 * bx1; cov(0, 1) += bx2 * by1; cov(0, 2) += bx2 * bz1;
        cov(1, 0) += by2 * bx1; cov(1, 1) += by2 * by1; cov(1, 2) += by2 * bz1;
        cov(2, 0) += bz2 * bx1; cov(2, 1) += bz2 * by1; cov(2, 2) += bz2 * bz1;
    }
    Eigen::Matrix3d r_svd = project_to_so3(cov);

    const double tol_sq = (2.0 * thresh_norm) * (2.0 * thresh_norm);
    auto pass_rot = [&](const Eigen::Matrix3d& R) {
        size_t ok = 0;
        for (size_t k = 0; k < n; ++k) {
            size_t i = matching_positions[k];
            double x1 = u1[i], y1 = v1[i];
            double pz = R(2, 0) * x1 + R(2, 1) * y1 + R(2, 2);
            if (pz <= 1e-4) continue;
            double inv_z = 1.0 / pz;
            double px = (R(0, 0) * x1 + R(0, 1) * y1 + R(0, 2)) * inv_z - u2[i];
            double py = (R(1, 0) * x1 + R(1, 1) * y1 + R(1, 2)) * inv_z - v2[i];
            if (px * px + py * py <= tol_sq) ++ok;
        }
        return static_cast<double>(ok) >= 0.45 * static_cast<double>(n);
    };
    if (pass_rot(r_est) || pass_rot(r_svd)) return true;

    std::vector<double> angles_deg(n);
    for (size_t k = 0; k < n; ++k) {
        double rx = r_svd(0, 0) * b1u[3 * k] + r_svd(0, 1) * b1u[3 * k + 1] + r_svd(0, 2) * b1u[3 * k + 2];
        double ry = r_svd(1, 0) * b1u[3 * k] + r_svd(1, 1) * b1u[3 * k + 1] + r_svd(1, 2) * b1u[3 * k + 2];
        double rz = r_svd(2, 0) * b1u[3 * k] + r_svd(2, 1) * b1u[3 * k + 1] + r_svd(2, 2) * b1u[3 * k + 2];
        double dot = std::min(1.0, std::max(-1.0, b2u[3 * k] * rx + b2u[3 * k + 1] * ry + b2u[3 * k + 2] * rz));
        angles_deg[k] = std::acos(dot) * kRad2Deg;
    }
    std::nth_element(angles_deg.begin(), angles_deg.begin() + n / 2, angles_deg.end());
    double med = angles_deg[n / 2];
    if ((n & 1u) == 0u) {
        med = 0.5 * (*std::max_element(angles_deg.begin(), angles_deg.begin() + n / 2) + med);
    }
    return med < 2.5;
}

// Batch multithreaded relative pose estimator for unresolved view-graph pairs.
inline nb::list estimate_relative_poses_batch_cpp(
    nb::list undist_xy_list,
    nb::list undist_valid_list,
    nb::list pair_jobs,  // (p_idx, idx1, idx2, config_int, corr_int32, thresh_norm, stored_E_or_None)
    int64_t min_inlier_num
) {
    const size_t n_imgs = static_cast<size_t>(nb::len(undist_xy_list));
    std::vector<KpView> norm_kps(n_imgs);
    std::vector<const uint8_t*> valids(n_imgs, nullptr);
    std::vector<size_t> valid_lens(n_imgs, 0);
    std::vector<nb::object> keepalive;
    keepalive.reserve(n_imgs * 2 + nb::len(pair_jobs) * 2);

    for (size_t i = 0; i < n_imgs; ++i) {
        nb::object o_xy = undist_xy_list[i];
        auto a_xy = nb::cast<nb::ndarray<const double, nb::ndim<2>>>(o_xy);
        keepalive.push_back(std::move(o_xy));
        norm_kps[i].ptr = a_xy.data();
        norm_kps[i].rows = a_xy.shape(0);
        norm_kps[i].s0 = a_xy.stride(0);
        norm_kps[i].s1 = a_xy.stride(1);

        nb::object o_v = undist_valid_list[i];
        auto a_v = nb::cast<nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig>>(o_v);
        keepalive.push_back(std::move(o_v));
        valids[i] = a_v.data();
        valid_lens[i] = a_v.shape(0);
    }

    struct Job {
        int64_t p_idx = 0;
        int32_t idx1 = 0;
        int32_t idx2 = 0;
        int32_t config = 0;
        InlView corr;
        double thresh_norm = 0.0;
        bool has_stored_E = false;
        Eigen::Matrix3d stored_E = Eigen::Matrix3d::Zero();
    };
    const size_t n_jobs = static_cast<size_t>(nb::len(pair_jobs));
    std::vector<Job> jobs(n_jobs);
    for (size_t j = 0; j < n_jobs; ++j) {
        nb::tuple t = nb::borrow<nb::tuple>(pair_jobs[j]);
        jobs[j].p_idx = nb::cast<int64_t>(t[0]);
        jobs[j].idx1 = nb::cast<int32_t>(t[1]);
        jobs[j].idx2 = nb::cast<int32_t>(t[2]);
        jobs[j].config = nb::cast<int32_t>(t[3]);
        nb::object o_corr = t[4];
        auto a_corr = nb::cast<nb::ndarray<const int32_t, nb::ndim<2>>>(o_corr);
        keepalive.push_back(std::move(o_corr));
        jobs[j].corr.ptr = a_corr.data();
        jobs[j].corr.rows = a_corr.shape(0);
        jobs[j].corr.s0 = a_corr.stride(0);
        jobs[j].corr.s1 = a_corr.stride(1);
        jobs[j].thresh_norm = nb::cast<double>(t[5]);
        if (!t[6].is_none()) {
            nb::object o_e = t[6];
            auto a_e = nb::cast<nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig>>(o_e);
            keepalive.push_back(std::move(o_e));
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    jobs[j].stored_E(r, c) = a_e.data()[3 * r + c];
            jobs[j].has_stored_E = true;
        }
    }

    struct Res {
        bool valid = false;
        bool is_pure_rot = false;
        bool has_t = false;
        bool has_E = false;
        bool has_H = false;
        bool used_stored = false;
        Eigen::Matrix3d R = Eigen::Matrix3d::Zero();
        Eigen::Vector3d t = Eigen::Vector3d::Zero();
        Eigen::Matrix3d E = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        std::vector<int32_t> inliers_flat;
    };
    std::vector<Res> results(n_jobs);

    // TwoViewConfig enum integer constants matching colmap_io.py:
    // CALIBRATED=2, UNCALIBRATED=3, PLANAR=4, PANORAMIC=5, PLANAR_OR_PANORAMIC=6
    {
        nb::gil_scoped_release release;
        parallel_for_chunks(n_jobs, 32, [&](size_t s, size_t e, unsigned int) {
            std::vector<double> u1, v1, u2, v2;
            std::vector<int32_t> m1, m2;
            std::vector<uint8_t> mask;
            std::vector<size_t> cheiral_pos;

            for (size_t j = s; j < e; ++j) {
                const Job& job = jobs[j];
                Res& res = results[j];
                if (job.corr.rows < 8) continue;

                const auto& xy1 = norm_kps[job.idx1];
                const auto& xy2 = norm_kps[job.idx2];
                const uint8_t* val1 = valids[job.idx1];
                const uint8_t* val2 = valids[job.idx2];
                const size_t n1 = valid_lens[job.idx1];
                const size_t n2 = valid_lens[job.idx2];

                u1.clear(); v1.clear(); u2.clear(); v2.clear();
                m1.clear(); m2.clear();
                u1.reserve(job.corr.rows); v1.reserve(job.corr.rows);
                u2.reserve(job.corr.rows); v2.reserve(job.corr.rows);
                m1.reserve(job.corr.rows); m2.reserve(job.corr.rows);

                for (size_t r = 0; r < job.corr.rows; ++r) {
                    int32_t k1 = job.corr.at(r, 0);
                    int32_t k2 = job.corr.at(r, 1);
                    if (k1 < 0 || static_cast<size_t>(k1) >= n1 || !val1[k1] ||
                        k2 < 0 || static_cast<size_t>(k2) >= n2 || !val2[k2]) {
                        continue;
                    }
                    u1.push_back(xy1.at(k1, 0)); v1.push_back(xy1.at(k1, 1));
                    u2.push_back(xy2.at(k2, 0)); v2.push_back(xy2.at(k2, 1));
                    m1.push_back(k1); m2.push_back(k2);
                }

                const size_t nm = m1.size();
                if (nm < 8) continue;
                const double thresh = job.thresh_norm;
                const double thresh_sq = thresh * thresh;
                const bool is_planar_cfg = (job.config == 4 || job.config == 5 || job.config == 6);
                const bool is_panoramic = (job.config == 5);
                const bool is_uncalibrated = (job.config == 3);

                bool has_e_pose = false;
                Eigen::Matrix3d e_R = Eigen::Matrix3d::Zero();
                Eigen::Vector3d e_t = Eigen::Vector3d::Zero();
                std::vector<int32_t> e_inl_flat;
                size_t e_cnt = 0;

                if (!is_panoramic) {
                    if (job.config == 2 && job.has_stored_E) {
                        Eigen::Matrix3d e_proj;
                        if (project_to_essential_manifold(job.stored_E, e_proj)) {
                            size_t req = std::max<size_t>(
                                static_cast<size_t>(min_inlier_num),
                                (9 * job.corr.rows + 9) / 10
                            );
                            mask.resize(nm);
                            size_t s_cnt = score_sampson_model(e_proj, u1.data(), v1.data(), u2.data(), v2.data(), nm, thresh_sq, mask);
                            if (s_cnt >= req) {
                                if (recover_pose_from_essential(e_proj, u1.data(), v1.data(), u2.data(), v2.data(),
                                        m1.data(), m2.data(), mask, nm, e_R, e_t, e_inl_flat) &&
                                    (e_inl_flat.size() / 2) >= req) {
                                    res.valid = true;
                                    res.has_t = true;
                                    res.has_E = true;
                                    res.used_stored = true;
                                    res.is_pure_rot = false;
                                    res.R = e_R;
                                    res.t = e_t;
                                    Eigen::Matrix3d tx;
                                    tx << 0.0, -e_t(2), e_t(1), e_t(2), 0.0, -e_t(0), -e_t(1), e_t(0), 0.0;
                                    res.E = tx * e_R;
                                    res.inliers_flat.swap(e_inl_flat);
                                    continue;
                                }
                            }
                        }
                    }

                    Eigen::Matrix3d E_est;
                    size_t ransac_cnt = 0;
                    mask.resize(nm);
                    if (estimate_essential_ransac(u1.data(), v1.data(), u2.data(), v2.data(), nm,
                            thresh, static_cast<uint64_t>(job.p_idx + 1), E_est, mask, ransac_cnt)) {
                        if (recover_pose_from_essential(E_est, u1.data(), v1.data(), u2.data(), v2.data(),
                                m1.data(), m2.data(), mask, nm, e_R, e_t, e_inl_flat, &cheiral_pos)) {
                            has_e_pose = true;
                            e_cnt = e_inl_flat.size() / 2;
                        }
                    }
                }

                bool pure_rot_screen = false;
                if (is_uncalibrated && has_e_pose && e_cnt >= 8) {
                    pure_rot_screen = looks_like_pure_rotation_inline(
                        u1.data(), v1.data(), u2.data(), v2.data(), m1.data(), e_cnt, cheiral_pos, e_R, thresh
                    );
                }

                bool check_homog = is_planar_cfg ||
                    (e_cnt < std::max<size_t>(8, static_cast<size_t>(min_inlier_num))) ||
                    pure_rot_screen;

                if (check_homog) {
                    Eigen::Matrix3d h_R, h_H;
                    Eigen::Vector3d h_t;
                    bool h_has_t = false, h_pure_rot = false;
                    std::vector<int32_t> h_inl_flat;
                    if (recover_homography_pose_single(
                            u1.data(), v1.data(), u2.data(), v2.data(), m1.data(), m2.data(), nm,
                            thresh, static_cast<uint64_t>(job.p_idx + 1),
                            h_R, h_t, h_has_t, h_pure_rot, h_H, h_inl_flat)) {
                        size_t h_cnt = h_inl_flat.size() / 2;
                        if (h_pure_rot && (
                            is_panoramic || h_cnt > e_cnt ||
                            ((is_uncalibrated || is_planar_cfg) && h_cnt >= static_cast<size_t>(0.95 * static_cast<double>(e_cnt)))
                        )) {
                            res.valid = true;
                            res.is_pure_rot = true;
                            res.has_t = false;
                            res.has_E = false;
                            res.has_H = true;
                            res.R = h_R;
                            res.H = h_H;
                            res.inliers_flat.swap(h_inl_flat);
                            continue;
                        }
                        if (!h_pure_rot && h_has_t && (
                            !has_e_pose ||
                            (is_planar_cfg ? (h_cnt >= e_cnt) : (h_cnt > static_cast<size_t>(1.15 * static_cast<double>(e_cnt))))
                        )) {
                            res.valid = true;
                            res.is_pure_rot = false;
                            res.has_t = true;
                            res.has_E = true;
                            res.has_H = true;
                            res.R = h_R;
                            res.t = h_t;
                            Eigen::Matrix3d tx;
                            tx << 0.0, -h_t(2), h_t(1), h_t(2), 0.0, -h_t(0), -h_t(1), h_t(0), 0.0;
                            res.E = tx * h_R;
                            res.H = h_H;
                            res.inliers_flat.swap(h_inl_flat);
                            continue;
                        }
                    }
                }

                if (has_e_pose) {
                    res.valid = true;
                    res.is_pure_rot = false;
                    res.has_t = true;
                    res.has_E = true;
                    res.has_H = false;
                    res.R = e_R;
                    res.t = e_t;
                    Eigen::Matrix3d tx;
                    tx << 0.0, -e_t(2), e_t(1), e_t(2), 0.0, -e_t(0), -e_t(1), e_t(0), 0.0;
                    res.E = tx * e_R;
                    res.inliers_flat.swap(e_inl_flat);
                }
            }
        });
    }

    nb::list out;
    for (size_t j = 0; j < n_jobs; ++j) {
        const Res& res = results[j];
        if (!res.valid) {
            out.append(nb::none());
            continue;
        }
        double* r_raw = new double[9];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) r_raw[3 * r + c] = res.R(r, c);
        auto r_arr = raw_to_numpy_2d(r_raw, 3, 3);

        nb::object t_obj = nb::none();
        if (res.has_t) {
            std::vector<double> tv{res.t(0), res.t(1), res.t(2)};
            t_obj = nb::cast(vec_to_numpy_1d(std::move(tv)));
        }
        nb::object e_obj = nb::none();
        if (res.has_E) {
            double* e_raw = new double[9];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) e_raw[3 * r + c] = res.E(r, c);
            e_obj = nb::cast(raw_to_numpy_2d(e_raw, 3, 3));
        }
        nb::object h_obj = nb::none();
        if (res.has_H) {
            double* h_raw = new double[9];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) h_raw[3 * r + c] = res.H(r, c);
            h_obj = nb::cast(raw_to_numpy_2d(h_raw, 3, 3));
        }
        size_t n_in = res.inliers_flat.size() / 2;
        int32_t* in_raw = new int32_t[std::max<size_t>(1, res.inliers_flat.size())];
        if (!res.inliers_flat.empty()) {
            std::memcpy(in_raw, res.inliers_flat.data(), res.inliers_flat.size() * sizeof(int32_t));
        }
        auto in_arr = raw_to_numpy_2d(in_raw, n_in, 2);
        out.append(nb::make_tuple(
            jobs[j].p_idx, res.is_pure_rot, r_arr, t_obj, e_obj, h_obj, in_arr, res.used_stored
        ));
    }
    return out;
}

inline nb::list estimate_fundamental_batch_cpp(
    nb::list centered_xy_list,
    nb::list centered_valid_list,
    nb::list f_jobs,  // (p_idx, idx1, idx2, corr_int32)
    double threshold_px = 3.0
) {
    const size_t n_imgs = static_cast<size_t>(nb::len(centered_xy_list));
    std::vector<KpView> ckps(n_imgs);
    std::vector<const uint8_t*> valids(n_imgs, nullptr);
    std::vector<size_t> valid_lens(n_imgs, 0);
    std::vector<nb::object> keepalive;
    keepalive.reserve(n_imgs * 2 + nb::len(f_jobs));

    for (size_t i = 0; i < n_imgs; ++i) {
        nb::object o_xy = centered_xy_list[i];
        auto a_xy = nb::cast<nb::ndarray<const double, nb::ndim<2>>>(o_xy);
        keepalive.push_back(std::move(o_xy));
        ckps[i].ptr = a_xy.data();
        ckps[i].rows = a_xy.shape(0);
        ckps[i].s0 = a_xy.stride(0);
        ckps[i].s1 = a_xy.stride(1);

        nb::object o_v = centered_valid_list[i];
        auto a_v = nb::cast<nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig>>(o_v);
        keepalive.push_back(std::move(o_v));
        valids[i] = a_v.data();
        valid_lens[i] = a_v.shape(0);
    }

    struct Job {
        int64_t p_idx = 0;
        int32_t idx1 = 0;
        int32_t idx2 = 0;
        InlView corr;
    };
    const size_t n_jobs = static_cast<size_t>(nb::len(f_jobs));
    std::vector<Job> jobs(n_jobs);
    for (size_t j = 0; j < n_jobs; ++j) {
        nb::tuple t = nb::borrow<nb::tuple>(f_jobs[j]);
        jobs[j].p_idx = nb::cast<int64_t>(t[0]);
        jobs[j].idx1 = nb::cast<int32_t>(t[1]);
        jobs[j].idx2 = nb::cast<int32_t>(t[2]);
        nb::object o_c = t[3];
        auto a_c = nb::cast<nb::ndarray<const int32_t, nb::ndim<2>>>(o_c);
        keepalive.push_back(std::move(o_c));
        jobs[j].corr.ptr = a_c.data();
        jobs[j].corr.rows = a_c.shape(0);
        jobs[j].corr.s0 = a_c.stride(0);
        jobs[j].corr.s1 = a_c.stride(1);
    }

    std::vector<uint8_t> ok_flags(n_jobs, 0);
    std::vector<Eigen::Matrix3d> F_out(n_jobs, Eigen::Matrix3d::Zero());
    {
        nb::gil_scoped_release release;
        parallel_for_chunks(n_jobs, 32, [&](size_t s, size_t e, unsigned int) {
            std::vector<double> u1, v1, u2, v2;
            std::vector<uint8_t> mask;
            for (size_t j = s; j < e; ++j) {
                const Job& job = jobs[j];
                if (job.corr.rows < 15) continue;
                const auto& xy1 = ckps[job.idx1];
                const auto& xy2 = ckps[job.idx2];
                const uint8_t* val1 = valids[job.idx1];
                const uint8_t* val2 = valids[job.idx2];
                const size_t n1 = valid_lens[job.idx1];
                const size_t n2 = valid_lens[job.idx2];

                u1.clear(); v1.clear(); u2.clear(); v2.clear();
                u1.reserve(job.corr.rows); v1.reserve(job.corr.rows);
                u2.reserve(job.corr.rows); v2.reserve(job.corr.rows);
                for (size_t r = 0; r < job.corr.rows; ++r) {
                    int32_t k1 = job.corr.at(r, 0);
                    int32_t k2 = job.corr.at(r, 1);
                    if (k1 < 0 || static_cast<size_t>(k1) >= n1 || !val1[k1] ||
                        k2 < 0 || static_cast<size_t>(k2) >= n2 || !val2[k2]) {
                        continue;
                    }
                    u1.push_back(xy1.at(k1, 0)); v1.push_back(xy1.at(k1, 1));
                    u2.push_back(xy2.at(k2, 0)); v2.push_back(xy2.at(k2, 1));
                }
                const size_t nm = u1.size();
                if (nm < 8) continue;
                if (nm > 500) {
                    // Subsample uniformly to match _estimate_centered_fundamental (max 500 matches).
                    for (size_t k = 0; k < 500; ++k) {
                        size_t src = (k * (nm - 1)) / 499;
                        u1[k] = u1[src]; v1[k] = v1[src];
                        u2[k] = u2[src]; v2[k] = v2[src];
                    }
                    u1.resize(500); v1.resize(500); u2.resize(500); v2.resize(500);
                }
                const size_t nm_sub = u1.size();
                Eigen::Matrix3d F;
                size_t cnt = 0;
                mask.resize(nm_sub);
                if (estimate_fundamental_ransac(u1.data(), v1.data(), u2.data(), v2.data(), nm_sub,
                        threshold_px, static_cast<uint64_t>(job.p_idx + 1000003), F, mask, cnt)) {
                    F_out[j] = F;
                    ok_flags[j] = 1;
                }
            }
        });
    }

    nb::list out;
    for (size_t j = 0; j < n_jobs; ++j) {
        if (!ok_flags[j]) {
            out.append(nb::none());
        } else {
            double* f_raw = new double[9];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) f_raw[3 * r + c] = F_out[j](r, c);
            out.append(nb::make_tuple(jobs[j].p_idx, raw_to_numpy_2d(f_raw, 3, 3)));
        }
    }
    return out;
}

}  // namespace perf_gs_sfm
