// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "tracks_accel.hpp"

namespace nb = nanobind;

namespace perf_gs_sfm {

inline constexpr double kGramNormFloor = 1e-12;

inline double eval_gram_cost_and_derivatives(
    const double* fx_vec,
    size_t n_cams,
    const int64_t* c1,
    const int64_t* c2,
    const int64_t* v1,
    const int64_t* v2,
    const double* a1,
    const double* b1,
    const double* a2,
    const double* b2,
    size_t m_opt,
    double f_scale,
    double* out_res,
    std::vector<double>* out_dr1,
    std::vector<double>* out_dr2
) {
    const double s2 = std::max(f_scale, 1e-6) * std::max(f_scale, 1e-6);
    if (out_dr1) out_dr1->resize(m_opt * 3);
    if (out_dr2) out_dr2->resize(m_opt * 3);

    double total_obj = 0.0;
    for (size_t i = 0; i < m_opt; ++i) {
        double f1 = fx_vec[c1[i]];
        double f2 = fx_vec[c2[i]];
        double f1_sq = f1 * f1;
        double f2_sq = f2 * f2;

        const double* a1i = a1 + 3 * i;
        const double* b1i = b1 + 3 * i;
        const double* a2i = a2 + 3 * i;
        const double* b2i = b2 + 3 * i;

        double v1x = f1_sq * a1i[0] + b1i[0];
        double v1y = f1_sq * a1i[1] + b1i[1];
        double v1z = f1_sq * a1i[2] + b1i[2];

        double v2x = f2_sq * a2i[0] + b2i[0];
        double v2y = f2_sq * a2i[1] + b2i[1];
        double v2z = f2_sq * a2i[2] + b2i[2];

        double n1 = std::max(std::sqrt(v1x * v1x + v1y * v1y + v1z * v1z), kGramNormFloor);
        double n2 = std::max(std::sqrt(v2x * v2x + v2y * v2y + v2z * v2z), kGramNormFloor);

        double inv_n1 = 1.0 / n1;
        double inv_n2 = 1.0 / n2;

        double h1x = v1x * inv_n1, h1y = v1y * inv_n1, h1z = v1z * inv_n1;
        double h2x = v2x * inv_n2, h2y = v2y * inv_n2, h2z = v2z * inv_n2;

        double r0 = h1x - h2x;
        double r1 = h1y - h2y;
        double r2 = h1z - h2z;

        out_res[3 * i + 0] = r0;
        out_res[3 * i + 1] = r1;
        out_res[3 * i + 2] = r2;

        total_obj += std::log1p((r0 * r0) / s2)
                   + std::log1p((r1 * r1) / s2)
                   + std::log1p((r2 * r2) / s2);

        if (out_dr1 && out_dr2) {
            double dot1 = h1x * a1i[0] + h1y * a1i[1] + h1z * a1i[2];
            double dot2 = h2x * a2i[0] + h2y * a2i[1] + h2z * a2i[2];
            double s1 = 2.0 * f1 * inv_n1;
            double s2_fac = -2.0 * f2 * inv_n2;

            double* d1 = out_dr1->data() + 3 * i;
            double* d2 = out_dr2->data() + 3 * i;
            d1[0] = s1 * (a1i[0] - dot1 * h1x);
            d1[1] = s1 * (a1i[1] - dot1 * h1y);
            d1[2] = s1 * (a1i[2] - dot1 * h1z);
            d2[0] = s2_fac * (a2i[0] - dot2 * h2x);
            d2[1] = s2_fac * (a2i[1] - dot2 * h2y);
            d2[2] = s2_fac * (a2i[2] - dot2 * h2z);
        }
    }
    return 0.5 * s2 * total_obj;
}

inline auto optimize_gram_focals_cpp(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> x0_arr,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> lb_arr,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> ub_arr,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> seed_fx_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> free_cams_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> c1_opt_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> c2_opt_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> v1_opt_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> v2_opt_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> a1_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> b1_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> a2_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> b2_arr,
    double f_scale,
    int max_iters
) {
    const size_t n_vars = x0_arr.shape(0);
    const size_t n_cams = seed_fx_arr.shape(0);
    const size_t m_opt = c1_opt_arr.shape(0);

    const double* lb = lb_arr.data();
    const double* ub = ub_arr.data();
    const int64_t* free_cams = free_cams_arr.data();
    const int64_t* c1 = c1_opt_arr.data();
    const int64_t* c2 = c2_opt_arr.data();
    const int64_t* v1 = v1_opt_arr.data();
    const int64_t* v2 = v2_opt_arr.data();
    const double* a1 = a1_arr.data();
    const double* b1 = b1_arr.data();
    const double* a2 = a2_arr.data();
    const double* b2 = b2_arr.data();

    std::vector<double> x(x0_arr.data(), x0_arr.data() + n_vars);
    std::vector<double> res(m_opt * 3);
    double final_cost = 0.0;

    {
        nb::gil_scoped_release release;
        std::vector<double> fx_vec(seed_fx_arr.data(), seed_fx_arr.data() + n_cams);
        auto unpack = [&](const std::vector<double>& xv) {
            for (size_t j = 0; j < n_vars; ++j) {
                fx_vec[static_cast<size_t>(free_cams[j])] = xv[j];
            }
        };

        std::vector<double> dr1, dr2;
        std::vector<double> res_cand(m_opt * 3);
        std::vector<double> x_cand(n_vars);

        const double s2 = std::max(f_scale, 1e-6) * std::max(f_scale, 1e-6);
        unpack(x);
        double cur_cost = eval_gram_cost_and_derivatives(
            fx_vec.data(), n_cams, c1, c2, v1, v2, a1, b1, a2, b2, m_opt, f_scale,
            res.data(), &dr1, &dr2
        );

        bool has_anchor = false;
        for (size_t i = 0; i < m_opt; ++i) {
            if (v1[i] < 0 || v2[i] < 0) {
                has_anchor = true;
                break;
            }
        }
        double lambda = has_anchor ? 1e-6 : 1e-4;
        const bool use_krylov = false;
        const bool use_sparse = (n_vars > 512);
        Eigen::MatrixXd H_dense;
        Eigen::VectorXd g_vec(n_vars);
        std::vector<Eigen::Triplet<double>> triplets;
        if (!use_sparse) {
            H_dense.resize(static_cast<Eigen::Index>(n_vars), static_cast<Eigen::Index>(n_vars));
        } else {
            triplets.reserve(m_opt * 4 + n_vars);
        }

        for (int it = 0; it < max_iters; ++it) {
            // IRLS weighted normal system H = J^T W J, g = J^T W r.
            g_vec.setZero();
            if (!use_sparse) {
                H_dense.setZero();
            } else {
                triplets.clear();
            }

            for (size_t i = 0; i < m_opt; ++i) {
                int64_t j1 = v1[i];
                int64_t j2 = v2[i];
                const double* r_i = res.data() + 3 * i;
                const double* d1_i = dr1.data() + 3 * i;
                const double* d2_i = dr2.data() + 3 * i;

                double h11 = 0.0, h22 = 0.0, h12 = 0.0;
                double g1 = 0.0, g2 = 0.0;
                for (int ch = 0; ch < 3; ++ch) {
                    double rch = r_i[ch];
                    double w = 1.0 / (1.0 + (rch * rch) / s2);
                    if (j1 >= 0 && j2 >= 0 && j1 == j2) {
                        double dc = d1_i[ch] + d2_i[ch];
                        h11 += w * dc * dc;
                        g1 += w * dc * rch;
                    } else {
                        if (j1 >= 0) {
                            h11 += w * d1_i[ch] * d1_i[ch];
                            g1 += w * d1_i[ch] * rch;
                        }
                        if (j2 >= 0) {
                            h22 += w * d2_i[ch] * d2_i[ch];
                            g2 += w * d2_i[ch] * rch;
                        }
                        if (j1 >= 0 && j2 >= 0) {
                            h12 += w * d1_i[ch] * d2_i[ch];
                        }
                    }
                }

                if (j1 >= 0 && j2 >= 0 && j1 == j2) {
                    g_vec(j1) += g1;
                    if (!use_sparse) {
                        H_dense(j1, j1) += h11;
                    } else {
                        triplets.emplace_back(static_cast<int>(j1), static_cast<int>(j1), h11);
                    }
                } else {
                    if (j1 >= 0) {
                        g_vec(j1) += g1;
                        if (!use_sparse) H_dense(j1, j1) += h11;
                        else triplets.emplace_back(static_cast<int>(j1), static_cast<int>(j1), h11);
                    }
                    if (j2 >= 0) {
                        g_vec(j2) += g2;
                        if (!use_sparse) H_dense(j2, j2) += h22;
                        else triplets.emplace_back(static_cast<int>(j2), static_cast<int>(j2), h22);
                    }
                    if (j1 >= 0 && j2 >= 0 && h12 != 0.0) {
                        if (!use_sparse) {
                            H_dense(j1, j2) += h12;
                            H_dense(j2, j1) += h12;
                        } else {
                            triplets.emplace_back(static_cast<int>(j1), static_cast<int>(j2), h12);
                            triplets.emplace_back(static_cast<int>(j2), static_cast<int>(j1), h12);
                        }
                    }
                }
            }

            bool accepted_iter = false;
            Eigen::VectorXd diag_base(n_vars);
            if (!use_sparse) {
                for (size_t j = 0; j < n_vars; ++j) {
                    diag_base(static_cast<Eigen::Index>(j)) = std::max(H_dense(j, j), 1e-16);
                }
            } else {
                Eigen::SparseMatrix<double> H_sp_base(static_cast<Eigen::Index>(n_vars), static_cast<Eigen::Index>(n_vars));
                H_sp_base.setFromTriplets(triplets.begin(), triplets.end());
                diag_base.setConstant(1e-16);
                for (int k = 0; k < H_sp_base.outerSize(); ++k) {
                    for (Eigen::SparseMatrix<double>::InnerIterator it_s(H_sp_base, k); it_s; ++it_s) {
                        if (it_s.row() == it_s.col()) {
                            diag_base(it_s.row()) = std::max(it_s.value(), 1e-16);
                        }
                    }
                }
            }

            // Projected gradient check normalized by diagonal Jacobi scale on active box bounds.
            double max_pg_scaled = 0.0;
            std::vector<uint8_t> clamped(n_vars, 0);
            for (size_t j = 0; j < n_vars; ++j) {
                double gj = g_vec(static_cast<Eigen::Index>(j));
                bool at_lo = (x[j] <= lb[j] + 1e-12) && (gj > 0.0);
                bool at_hi = (x[j] >= ub[j] - 1e-12) && (gj < 0.0);
                if (at_lo || at_hi) {
                    clamped[j] = 1;
                } else {
                    double dj = std::sqrt(diag_base(static_cast<Eigen::Index>(j)));
                    max_pg_scaled = std::max(max_pg_scaled, std::abs(gj) / dj);
                }
            }
            if (max_pg_scaled < 1e-12) {
                break;
            }

            for (int tries = 0; tries < 10; ++tries) {
                Eigen::VectorXd dx;
                if (!use_sparse) {
                    Eigen::MatrixXd A = H_dense;
                    Eigen::VectorXd rhs = -g_vec;
                    for (size_t j = 0; j < n_vars; ++j) {
                        if (clamped[j]) {
                            A.row(static_cast<Eigen::Index>(j)).setZero();
                            A.col(static_cast<Eigen::Index>(j)).setZero();
                            A(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(j)) = 1.0;
                            rhs(static_cast<Eigen::Index>(j)) = 0.0;
                        } else {
                            A(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(j)) +=
                                lambda * diag_base(static_cast<Eigen::Index>(j));
                        }
                    }
                    dx = A.ldlt().solve(rhs);
                } else {
                    std::vector<Eigen::Triplet<double>> damp_trips;
                    damp_trips.reserve(triplets.size() + n_vars);
                    Eigen::VectorXd rhs = -g_vec;
                    for (const auto& t : triplets) {
                        if (!clamped[static_cast<size_t>(t.row())] &&
                            !clamped[static_cast<size_t>(t.col())]) {
                            damp_trips.push_back(t);
                        }
                    }
                    for (size_t j = 0; j < n_vars; ++j) {
                        if (clamped[j]) {
                            damp_trips.emplace_back(static_cast<int>(j), static_cast<int>(j), 1.0);
                            rhs(static_cast<Eigen::Index>(j)) = 0.0;
                        } else {
                            damp_trips.emplace_back(
                                static_cast<int>(j), static_cast<int>(j),
                                lambda * diag_base(static_cast<Eigen::Index>(j))
                            );
                        }
                    }
                    Eigen::SparseMatrix<double> A(static_cast<Eigen::Index>(n_vars), static_cast<Eigen::Index>(n_vars));
                    A.setFromTriplets(damp_trips.begin(), damp_trips.end());
                    if (use_krylov) {
                        Eigen::ConjugateGradient<
                            Eigen::SparseMatrix<double>,
                            Eigen::Lower | Eigen::Upper,
                            Eigen::DiagonalPreconditioner<double>> cg;
                        cg.setMaxIterations(16);
                        cg.setTolerance(1e-6);
                        cg.compute(A);
                        dx = cg.solve(rhs);
                    } else {
                        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
                        solver.compute(A);
                        if (solver.info() != Eigen::Success) {
                            lambda *= 4.0;
                            continue;
                        }
                        dx = solver.solve(rhs);
                    }
                }

                if (!dx.allFinite()) {
                    lambda *= 4.0;
                    continue;
                }

                double max_rel_step = 0.0;
                for (size_t j = 0; j < n_vars; ++j) {
                    double xj = x[j] + dx(static_cast<Eigen::Index>(j));
                    xj = std::min(ub[j], std::max(lb[j], xj));
                    x_cand[j] = xj;
                    max_rel_step = std::max(
                        max_rel_step,
                        std::abs(xj - x[j]) / std::max(std::abs(x[j]), 1.0)
                    );
                }

                if (max_rel_step < 1e-10) {
                    accepted_iter = true;
                    lambda = -1.0;  // Signal converged step.
                    break;
                }

                unpack(x_cand);
                double cand_cost = eval_gram_cost_and_derivatives(
                    fx_vec.data(), n_cams, c1, c2, v1, v2, a1, b1, a2, b2, m_opt, f_scale,
                    res_cand.data(), nullptr, nullptr
                );

                if (cand_cost < cur_cost) {
                    bool rel_tol = ((cur_cost - cand_cost) <= 1e-10 * cur_cost) && (max_rel_step <= 1e-6);
                    x.swap(x_cand);
                    cur_cost = eval_gram_cost_and_derivatives(
                        fx_vec.data(), n_cams, c1, c2, v1, v2, a1, b1, a2, b2, m_opt, f_scale,
                        res.data(), &dr1, &dr2
                    );
                    lambda = std::max(lambda * 0.3, 1e-12);
                    accepted_iter = true;
                    if (rel_tol || cur_cost <= 1e-18) {
                        lambda = -1.0;
                    }
                    break;
                }
                lambda *= 4.0;
            }
            if (!accepted_iter || lambda < 0.0) {
                break;
            }
        }
        final_cost = cur_cost;
    }

    return nb::make_tuple(
        vec_to_numpy_1d(std::move(x)),
        vec_to_numpy_1d(std::move(res)),
        final_cost
    );
}

inline bool looks_like_pure_rotation_cpp(
    nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> p1_arr,
    nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> p2_arr,
    nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig> r_est_arr,
    double thresh_norm
) {
    const size_t n = p1_arr.shape(0);
    if (n < 8) {
        return true;
    }
    const double* p1 = p1_arr.data();
    const double* p2 = p2_arr.data();
    const double* r_in = r_est_arr.data();

    Eigen::Matrix3d r_est;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            r_est(i, j) = r_in[3 * i + j];
        }
    }

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    std::vector<double> b1u(n * 3);
    std::vector<double> b2u(n * 3);

    for (size_t k = 0; k < n; ++k) {
        double u1 = p1[2 * k + 0], v1 = p1[2 * k + 1];
        double n1 = 1.0 / std::sqrt(u1 * u1 + v1 * v1 + 1.0);
        double x1 = u1 * n1, y1 = v1 * n1, z1 = n1;

        double u2 = p2[2 * k + 0], v2 = p2[2 * k + 1];
        double n2 = 1.0 / std::sqrt(u2 * u2 + v2 * v2 + 1.0);
        double x2 = u2 * n2, y2 = v2 * n2, z2 = n2;

        b1u[3 * k + 0] = x1; b1u[3 * k + 1] = y1; b1u[3 * k + 2] = z1;
        b2u[3 * k + 0] = x2; b2u[3 * k + 1] = y2; b2u[3 * k + 2] = z2;

        // cov = sum b2_u * b1_u^T
        cov(0, 0) += x2 * x1; cov(0, 1) += x2 * y1; cov(0, 2) += x2 * z1;
        cov(1, 0) += y2 * x1; cov(1, 1) += y2 * y1; cov(1, 2) += y2 * z1;
        cov(2, 0) += z2 * x1; cov(2, 1) += z2 * y1; cov(2, 2) += z2 * z1;
    }

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d r_svd = svd.matrixU() * svd.matrixV().transpose();
    if (r_svd.determinant() < 0.0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1.0;
        r_svd = U * svd.matrixV().transpose();
    }

    const double tol_sq = (2.0 * thresh_norm) * (2.0 * thresh_norm);
    const size_t min_cnt = static_cast<size_t>(std::ceil(0.45 * static_cast<double>(n)));

    auto pass_rot = [&](const Eigen::Matrix3d& R) -> bool {
        size_t ok = 0;
        for (size_t k = 0; k < n; ++k) {
            double u1 = p1[2 * k + 0], v1 = p1[2 * k + 1];
            double pz = R(2, 0) * u1 + R(2, 1) * v1 + R(2, 2);
            if (pz <= 1e-4) {
                continue;
            }
            double inv_z = 1.0 / pz;
            double px = (R(0, 0) * u1 + R(0, 1) * v1 + R(0, 2)) * inv_z - p2[2 * k + 0];
            double py = (R(1, 0) * u1 + R(1, 1) * v1 + R(1, 2)) * inv_z - p2[2 * k + 1];
            if (px * px + py * py <= tol_sq) {
                ++ok;
            }
        }
        return static_cast<double>(ok) >= 0.45 * static_cast<double>(n);
    };

    if (pass_rot(r_est) || pass_rot(r_svd)) {
        return true;
    }

    std::vector<double> angles_deg(n);
    for (size_t k = 0; k < n; ++k) {
        double x1 = b1u[3 * k + 0], y1 = b1u[3 * k + 1], z1 = b1u[3 * k + 2];
        double rx = r_svd(0, 0) * x1 + r_svd(0, 1) * y1 + r_svd(0, 2) * z1;
        double ry = r_svd(1, 0) * x1 + r_svd(1, 1) * y1 + r_svd(1, 2) * z1;
        double rz = r_svd(2, 0) * x1 + r_svd(2, 1) * y1 + r_svd(2, 2) * z1;
        double dot = b2u[3 * k + 0] * rx + b2u[3 * k + 1] * ry + b2u[3 * k + 2] * rz;
        dot = std::min(1.0, std::max(-1.0, dot));
        angles_deg[k] = std::acos(dot) * kRad2Deg;
    }
    std::nth_element(angles_deg.begin(), angles_deg.begin() + n / 2, angles_deg.end());
    double med = angles_deg[n / 2];
    if ((n & 1u) == 0u) {
        double lo = *std::max_element(angles_deg.begin(), angles_deg.begin() + n / 2);
        med = 0.5 * (lo + med);
    }
    (void)min_cnt;
    return med < 2.5;
}

inline auto eval_gram_fun_cpp(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> x_free_arr,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> seed_fx_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> free_cams_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> c1_opt_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> c2_opt_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> a1_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> b1_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> a2_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> b2_arr
) {
    const size_t n_vars = x_free_arr.shape(0);
    const size_t n_cams = seed_fx_arr.shape(0);
    const size_t m_opt = c1_opt_arr.shape(0);
    std::vector<double> fx(seed_fx_arr.data(), seed_fx_arr.data() + n_cams);
    const double* xf = x_free_arr.data();
    const int64_t* fc = free_cams_arr.data();
    for (size_t j = 0; j < n_vars; ++j) {
        fx[static_cast<size_t>(fc[j])] = xf[j];
    }
    const int64_t* c1 = c1_opt_arr.data();
    const int64_t* c2 = c2_opt_arr.data();
    const double* a1 = a1_arr.data();
    const double* b1 = b1_arr.data();
    const double* a2 = a2_arr.data();
    const double* b2 = b2_arr.data();

    std::vector<double> res(m_opt * 3);
    for (size_t i = 0; i < m_opt; ++i) {
        double f1sq = fx[static_cast<size_t>(c1[i])] * fx[static_cast<size_t>(c1[i])];
        double f2sq = fx[static_cast<size_t>(c2[i])] * fx[static_cast<size_t>(c2[i])];
        const double* a1i = a1 + 3 * i;
        const double* b1i = b1 + 3 * i;
        const double* a2i = a2 + 3 * i;
        const double* b2i = b2 + 3 * i;

        double v1x = f1sq * a1i[0] + b1i[0], v1y = f1sq * a1i[1] + b1i[1], v1z = f1sq * a1i[2] + b1i[2];
        double v2x = f2sq * a2i[0] + b2i[0], v2y = f2sq * a2i[1] + b2i[1], v2z = f2sq * a2i[2] + b2i[2];
        double inv_n1 = 1.0 / std::max(std::sqrt(v1x * v1x + v1y * v1y + v1z * v1z), kGramNormFloor);
        double inv_n2 = 1.0 / std::max(std::sqrt(v2x * v2x + v2y * v2y + v2z * v2z), kGramNormFloor);
        res[3 * i + 0] = v1x * inv_n1 - v2x * inv_n2;
        res[3 * i + 1] = v1y * inv_n1 - v2y * inv_n2;
        res[3 * i + 2] = v1z * inv_n1 - v2z * inv_n2;
    }
    return vec_to_numpy_1d(std::move(res));
}

inline auto eval_gram_jac_csc_cpp(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> x_free_arr,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> seed_fx_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> free_cams_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> c1_opt_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> c2_opt_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> v1_opt_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> v2_opt_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> a1_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> b1_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> a2_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> b2_arr
) {
    const size_t n_vars = x_free_arr.shape(0);
    const size_t n_cams = seed_fx_arr.shape(0);
    const size_t m_opt = c1_opt_arr.shape(0);
    std::vector<double> fx(seed_fx_arr.data(), seed_fx_arr.data() + n_cams);
    const double* xf = x_free_arr.data();
    const int64_t* fc = free_cams_arr.data();
    for (size_t j = 0; j < n_vars; ++j) {
        fx[static_cast<size_t>(fc[j])] = xf[j];
    }

    const int64_t* c1 = c1_opt_arr.data();
    const int64_t* c2 = c2_opt_arr.data();
    const int64_t* v1 = v1_opt_arr.data();
    const int64_t* v2 = v2_opt_arr.data();
    const double* a1 = a1_arr.data();
    const double* b1 = b1_arr.data();
    const double* a2 = a2_arr.data();
    const double* b2 = b2_arr.data();

    // Count non-zeros per column to build sorted canonical CSC without sorting.
    std::vector<int64_t> indptr(n_vars + 1, 0);
    for (size_t i = 0; i < m_opt; ++i) {
        int64_t j1 = v1[i];
        int64_t j2 = v2[i];
        if (j1 >= 0 && j1 == j2) {
            indptr[static_cast<size_t>(j1) + 1] += 3;
        } else {
            if (j1 >= 0) indptr[static_cast<size_t>(j1) + 1] += 3;
            if (j2 >= 0) indptr[static_cast<size_t>(j2) + 1] += 3;
        }
    }
    for (size_t j = 0; j < n_vars; ++j) {
        indptr[j + 1] += indptr[j];
    }
    const size_t nnz = static_cast<size_t>(indptr.back());
    std::vector<int64_t> indices(nnz);
    std::vector<double> data(nnz);
    std::vector<int64_t> cursor = indptr;

    for (size_t i = 0; i < m_opt; ++i) {
        double f1 = fx[static_cast<size_t>(c1[i])];
        double f2 = fx[static_cast<size_t>(c2[i])];
        double f1sq = f1 * f1, f2sq = f2 * f2;
        const double* a1i = a1 + 3 * i;
        const double* b1i = b1 + 3 * i;
        const double* a2i = a2 + 3 * i;
        const double* b2i = b2 + 3 * i;

        double v1x = f1sq * a1i[0] + b1i[0], v1y = f1sq * a1i[1] + b1i[1], v1z = f1sq * a1i[2] + b1i[2];
        double v2x = f2sq * a2i[0] + b2i[0], v2y = f2sq * a2i[1] + b2i[1], v2z = f2sq * a2i[2] + b2i[2];
        double inv_n1 = 1.0 / std::max(std::sqrt(v1x * v1x + v1y * v1y + v1z * v1z), kGramNormFloor);
        double inv_n2 = 1.0 / std::max(std::sqrt(v2x * v2x + v2y * v2y + v2z * v2z), kGramNormFloor);
        double h1x = v1x * inv_n1, h1y = v1y * inv_n1, h1z = v1z * inv_n1;
        double h2x = v2x * inv_n2, h2y = v2y * inv_n2, h2z = v2z * inv_n2;

        double dot1 = h1x * a1i[0] + h1y * a1i[1] + h1z * a1i[2];
        double dot2 = h2x * a2i[0] + h2y * a2i[1] + h2z * a2i[2];
        double s1 = 2.0 * f1 * inv_n1;
        double s2 = -2.0 * f2 * inv_n2;

        double d1[3] = {s1 * (a1i[0] - dot1 * h1x), s1 * (a1i[1] - dot1 * h1y), s1 * (a1i[2] - dot1 * h1z)};
        double d2[3] = {s2 * (a2i[0] - dot2 * h2x), s2 * (a2i[1] - dot2 * h2y), s2 * (a2i[2] - dot2 * h2z)};

        int64_t base_r = static_cast<int64_t>(3 * i);
        int64_t j1 = v1[i];
        int64_t j2 = v2[i];
        if (j1 >= 0 && j1 == j2) {
            int64_t pos = cursor[static_cast<size_t>(j1)];
            cursor[static_cast<size_t>(j1)] = pos + 3;
            for (int ch = 0; ch < 3; ++ch) {
                indices[static_cast<size_t>(pos + ch)] = base_r + ch;
                data[static_cast<size_t>(pos + ch)] = d1[ch] + d2[ch];
            }
        } else {
            if (j1 >= 0) {
                int64_t pos = cursor[static_cast<size_t>(j1)];
                cursor[static_cast<size_t>(j1)] = pos + 3;
                for (int ch = 0; ch < 3; ++ch) {
                    indices[static_cast<size_t>(pos + ch)] = base_r + ch;
                    data[static_cast<size_t>(pos + ch)] = d1[ch];
                }
            }
            if (j2 >= 0) {
                int64_t pos = cursor[static_cast<size_t>(j2)];
                cursor[static_cast<size_t>(j2)] = pos + 3;
                for (int ch = 0; ch < 3; ++ch) {
                    indices[static_cast<size_t>(pos + ch)] = base_r + ch;
                    data[static_cast<size_t>(pos + ch)] = d2[ch];
                }
            }
        }
    }
    return nb::make_tuple(
        vec_to_numpy_1d(std::move(data)),
        vec_to_numpy_1d(std::move(indices)),
        vec_to_numpy_1d(std::move(indptr))
    );
}

inline bool extract_single_gram(const Eigen::Matrix3d& f_tilde, double out12[12]) {
    static constexpr double kSqrt2 = 1.4142135623730950488;
    double fn = f_tilde.norm();
    if (!std::isfinite(fn) || fn <= 1e-15 || !f_tilde.allFinite()) return false;
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(f_tilde / fn, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const auto s = svd.singularValues();
    double s1 = s(0), s2 = s(1), s3 = s(2);
    if (s1 <= 1e-15 || (s2 / s1) < 1e-4 || (s3 / s1) > 2e-2) return false;
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();
    if (U.determinant() < 0.0) U.col(2) *= -1.0;
    if (V.determinant() < 0.0) V.col(2) *= -1.0;

    auto v1 = V.col(0), v2 = V.col(1);
    auto u1 = U.col(0), u2 = U.col(1);
    out12[0] = s1 * s1 * (v1(0) * v1(0) + v1(1) * v1(1));
    out12[1] = s2 * s2 * (v2(0) * v2(0) + v2(1) * v2(1));
    out12[2] = kSqrt2 * s1 * s2 * (v1(0) * v2(0) + v1(1) * v2(1));
    out12[3] = s1 * s1 * (v1(2) * v1(2));
    out12[4] = s2 * s2 * (v2(2) * v2(2));
    out12[5] = kSqrt2 * s1 * s2 * (v1(2) * v2(2));

    Eigen::Vector3d w1 = -u2, w2 = u1;
    out12[6] = w1(0) * w1(0) + w1(1) * w1(1);
    out12[7] = w2(0) * w2(0) + w2(1) * w2(1);
    out12[8] = kSqrt2 * (w1(0) * w2(0) + w1(1) * w2(1));
    out12[9] = w1(2) * w1(2);
    out12[10] = w2(2) * w2(2);
    out12[11] = kSqrt2 * (w1(2) * w2(2));
    return true;
}

inline auto extract_gram_batch_cpp(
    nb::list stored_jobs  // (p_idx, F_3x3, cx1, cy1, asp1, cx2, cy2, asp2, fref)
) {
    const size_t n = static_cast<size_t>(nb::len(stored_jobs));
    struct GJob {
        int64_t p_idx = 0;
        Eigen::Matrix3d F = Eigen::Matrix3d::Zero();
        double cx1 = 0, cy1 = 0, asp1 = 1, cx2 = 0, cy2 = 0, asp2 = 1, fref = 1;
    };
    std::vector<GJob> jobs(n);
    std::vector<nb::object> keepalive;
    keepalive.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        nb::tuple t = nb::borrow<nb::tuple>(stored_jobs[i]);
        jobs[i].p_idx = nb::cast<int64_t>(t[0]);
        nb::object o_f = t[1];
        auto a_f = nb::cast<nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig>>(o_f);
        keepalive.push_back(std::move(o_f));
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) jobs[i].F(r, c) = a_f.data()[3 * r + c];
        jobs[i].cx1 = nb::cast<double>(t[2]);
        jobs[i].cy1 = nb::cast<double>(t[3]);
        jobs[i].asp1 = nb::cast<double>(t[4]);
        jobs[i].cx2 = nb::cast<double>(t[5]);
        jobs[i].cy2 = nb::cast<double>(t[6]);
        jobs[i].asp2 = nb::cast<double>(t[7]);
        jobs[i].fref = nb::cast<double>(t[8]);
    }

    std::vector<uint8_t> ok_flags(n, 0);
    std::vector<double> g_raw(n * 12, 0.0);
    std::vector<double> gs_raw(n * 12, 0.0);
    std::vector<uint8_t> gs_ok(n, 0);

    {
        nb::gil_scoped_release release;
        parallel_for_chunks(n, 64, [&](size_t s, size_t e, unsigned int) {
            for (size_t i = s; i < e; ++i) {
                const auto& jb = jobs[i];
                Eigen::Matrix3d M1 = Eigen::Matrix3d::Zero();
                M1(0, 0) = 1.0; M1(0, 2) = jb.cx1;
                M1(1, 1) = jb.asp1; M1(1, 2) = jb.cy1;
                M1(2, 2) = 1.0;

                Eigen::Matrix3d M2 = Eigen::Matrix3d::Zero();
                M2(0, 0) = 1.0; M2(0, 2) = jb.cx2;
                M2(1, 1) = jb.asp2; M2(1, 2) = jb.cy2;
                M2(2, 2) = 1.0;

                Eigen::Matrix3d ft = M2.transpose() * jb.F * M1;
                if (!extract_single_gram(ft, &g_raw[i * 12])) continue;
                ok_flags[i] = 1;

                Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
                S(0, 0) = jb.fref; S(1, 1) = jb.fref; S(2, 2) = 1.0;
                if (extract_single_gram(S * ft * S, &gs_raw[i * 12])) {
                    gs_ok[i] = 1;
                }
            }
        });
    }

    nb::list out;
    for (size_t i = 0; i < n; ++i) {
        if (!ok_flags[i]) continue;
        auto mk3 = [](const double* p) {
            std::vector<double> v(p, p + 3);
            return vec_to_numpy_1d(std::move(v));
        };
        nb::tuple g = nb::make_tuple(
            mk3(&g_raw[i * 12 + 0]), mk3(&g_raw[i * 12 + 3]),
            mk3(&g_raw[i * 12 + 6]), mk3(&g_raw[i * 12 + 9])
        );
        nb::object gs = nb::none();
        if (gs_ok[i]) {
            gs = nb::make_tuple(
                mk3(&gs_raw[i * 12 + 0]), mk3(&gs_raw[i * 12 + 3]),
                mk3(&gs_raw[i * 12 + 6]), mk3(&gs_raw[i * 12 + 9])
            );
        }
        out.append(nb::make_tuple(jobs[i].p_idx, g, gs, jobs[i].fref));
    }
    return out;
}

}  // namespace perf_gs_sfm
