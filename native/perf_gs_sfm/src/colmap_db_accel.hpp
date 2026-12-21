// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "tracks_accel.hpp"

namespace nb = nanobind;

namespace perf_gs_sfm {

inline constexpr int64_t kColmapMaxImageId = 2147483647LL;
inline constexpr uint32_t kInt32MaxU32 = 2147483647u;

inline std::pair<int64_t, int64_t> decode_colmap_pair_id(int64_t pair_id) noexcept {
    int64_t id2 = pair_id % kColmapMaxImageId;
    int64_t id1 = (pair_id - id2) / kColmapMaxImageId;
    return {id1, id2};
}

inline bool sanitize_3x3_f64(const void* data, size_t n_bytes, bool transpose, double out[9]) noexcept {
    if (!data || n_bytes != 9 * sizeof(double)) {
        return false;
    }
    double tmp[9];
    std::memcpy(tmp, data, 9 * sizeof(double));
    double sq_norm = 0.0;
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(tmp[i])) {
            return false;
        }
        sq_norm += tmp[i] * tmp[i];
    }
    if (!std::isfinite(sq_norm) || sq_norm <= 1e-30) {
        return false;
    }
    if (transpose) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                out[3 * r + c] = tmp[3 * c + r];
            }
        }
    } else {
        std::memcpy(out, tmp, 9 * sizeof(double));
    }
    return true;
}

inline void sanitize_u32_corr(
    const uint32_t* raw,
    size_t rows,
    bool swapped,
    size_t n1,
    size_t n2,
    const std::vector<uint8_t>& fin1,
    const std::vector<uint8_t>& fin2,
    bool has_fin1,
    bool has_fin2,
    std::vector<int32_t>& out_flat
) {
    out_flat.clear();
    if (rows == 0 || n1 == 0 || n2 == 0) {
        return;
    }
    // Check max <= INT32_MAX first (colmap_io parity).
    for (size_t r = 0; r < rows * 2; ++r) {
        if (raw[r] > kInt32MaxU32) {
            return;
        }
    }

    out_flat.reserve(rows * 2);
    int32_t prev_u = -1;
    bool strictly_inc = true;
    for (size_t r = 0; r < rows; ++r) {
        uint32_t a = swapped ? raw[2 * r + 1] : raw[2 * r + 0];
        uint32_t b = swapped ? raw[2 * r + 0] : raw[2 * r + 1];
        if (a >= n1 || b >= n2) continue;
        if (has_fin1 && !fin1[a]) continue;
        if (has_fin2 && !fin2[b]) continue;
        int32_t iu = static_cast<int32_t>(a);
        int32_t iv = static_cast<int32_t>(b);
        if (iu <= prev_u) strictly_inc = false;
        prev_u = iu;
        out_flat.push_back(iu);
        out_flat.push_back(iv);
    }

    const size_t cnt = out_flat.size() / 2;
    if (cnt <= 1 || strictly_inc) {
        return;
    }
    // Deduplicate (u, v) pairs preserving first occurrence.
    std::unordered_set<uint64_t> seen;
    seen.reserve(cnt * 2);
    size_t write = 0;
    for (size_t i = 0; i < cnt; ++i) {
        uint32_t u = static_cast<uint32_t>(out_flat[2 * i]);
        uint32_t v = static_cast<uint32_t>(out_flat[2 * i + 1]);
        uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
        if (seen.insert(key).second) {
            out_flat[2 * write] = static_cast<int32_t>(u);
            out_flat[2 * write + 1] = static_cast<int32_t>(v);
            ++write;
        }
    }
    out_flat.resize(write * 2);
}

inline auto unpack_colmap_db_cpp(
    int64_t num_images,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> orig_img_ids_arr,
    nb::list kp_rows,
    nb::list raw_match_counts_rows,
    nb::list tvg_rows,
    nb::list raw_fallback_rows,
    nb::list invalid_tvg_pids_list,
    nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig> cam_prior_per_img_arr,
    int64_t min_num_inliers,
    bool first_pair_only
) {
    const size_t n_imgs = static_cast<size_t>(num_images);
    const int64_t* orig_ids = orig_img_ids_arr.data();
    const uint8_t* cam_priors = cam_prior_per_img_arr.data();

    std::unordered_map<int64_t, int32_t> img_id_to_idx;
    img_id_to_idx.reserve(n_imgs * 2 + 16);
    for (size_t i = 0; i < n_imgs; ++i) {
        img_id_to_idx[orig_ids[i]] = static_cast<int32_t>(i);
    }

    // Parse keypoint blobs and validate column/byte dimensions before releasing GIL.
    struct RawKpEntry {
        int32_t img_idx = -1;
        int64_t rows = 0;
        int64_t cols = 0;
        const float* data = nullptr;
        size_t n_bytes = 0;
    };
    std::vector<nb::object> keepalive;
    std::vector<RawKpEntry> kp_entries;
    kp_entries.reserve(static_cast<size_t>(nb::len(kp_rows)));

    for (size_t i = 0; i < static_cast<size_t>(nb::len(kp_rows)); ++i) {
        nb::tuple row = nb::borrow<nb::tuple>(kp_rows[i]);
        int64_t orig_id = nb::cast<int64_t>(row[0]);
        auto it = img_id_to_idx.find(orig_id);
        if (it == img_id_to_idx.end()) continue;
        int64_t r = row[1].is_none() ? 0 : nb::cast<int64_t>(row[1]);
        int64_t c = row[2].is_none() ? 0 : nb::cast<int64_t>(row[2]);
        if (r <= 0) continue;
        if (c != 2 && c != 4 && c != 6) {
            throw std::invalid_argument(
                "keypoints row has invalid column count; expected 2, 4, or 6"
            );
        }
        if (row[3].is_none()) {
            throw std::invalid_argument("keypoints blob is null for non-empty row count");
        }
        nb::bytes b = nb::borrow<nb::bytes>(row[3]);
        if (b.size() != static_cast<size_t>(r * c) * sizeof(float)) {
            throw std::invalid_argument("keypoints blob size mismatch with (rows, cols) float32");
        }
        keepalive.push_back(nb::borrow<nb::object>(row[3]));
        kp_entries.push_back(RawKpEntry{
            it->second, r, c, reinterpret_cast<const float*>(b.c_str()), b.size()
        });
    }

    std::unordered_map<int64_t, int64_t> raw_counts;
    raw_counts.reserve(static_cast<size_t>(nb::len(raw_match_counts_rows)) * 2 + 16);
    for (size_t i = 0; i < static_cast<size_t>(nb::len(raw_match_counts_rows)); ++i) {
        nb::tuple row = nb::borrow<nb::tuple>(raw_match_counts_rows[i]);
        raw_counts[nb::cast<int64_t>(row[0])] = nb::cast<int64_t>(row[1]);
    }

    std::unordered_set<int64_t> invalid_tvg_pids;
    invalid_tvg_pids.reserve(static_cast<size_t>(nb::len(invalid_tvg_pids_list)) * 2 + 16);
    for (size_t i = 0; i < static_cast<size_t>(nb::len(invalid_tvg_pids_list)); ++i) {
        invalid_tvg_pids.insert(nb::cast<int64_t>(invalid_tvg_pids_list[i]));
    }

    struct RawTvgEntry {
        int64_t pid = 0;
        int64_t rows = 0;
        int64_t cols = 0;
        const uint32_t* data = nullptr;
        size_t data_bytes = 0;
        int32_t cfg = 0;
        const void* f_ptr = nullptr;
        size_t f_bytes = 0;
        const void* e_ptr = nullptr;
        size_t e_bytes = 0;
        const void* h_ptr = nullptr;
        size_t h_bytes = 0;
    };
    std::vector<RawTvgEntry> tvg_entries;
    tvg_entries.reserve(static_cast<size_t>(nb::len(tvg_rows)));
    for (size_t i = 0; i < static_cast<size_t>(nb::len(tvg_rows)); ++i) {
        nb::tuple row = nb::borrow<nb::tuple>(tvg_rows[i]);
        RawTvgEntry ent;
        ent.pid = nb::cast<int64_t>(row[0]);
        ent.rows = nb::cast<int64_t>(row[1]);
        ent.cols = nb::cast<int64_t>(row[2]);
        if (!row[3].is_none()) {
            nb::bytes b = nb::borrow<nb::bytes>(row[3]);
            keepalive.push_back(nb::borrow<nb::object>(row[3]));
            ent.data = reinterpret_cast<const uint32_t*>(b.c_str());
            ent.data_bytes = b.size();
        }
        ent.cfg = nb::cast<int32_t>(row[4]);
        auto get_mat_blob = [&](nb::handle h_obj, const void*& ptr, size_t& sz) {
            if (!h_obj.is_none()) {
                nb::bytes b = nb::borrow<nb::bytes>(h_obj);
                keepalive.push_back(nb::borrow<nb::object>(h_obj));
                ptr = b.c_str();
                sz = b.size();
            }
        };
        get_mat_blob(row[5], ent.f_ptr, ent.f_bytes);
        get_mat_blob(row[6], ent.e_ptr, ent.e_bytes);
        get_mat_blob(row[7], ent.h_ptr, ent.h_bytes);
        tvg_entries.push_back(ent);
    }

    struct RawMatchEntry {
        int64_t pid = 0;
        int64_t rows = 0;
        int64_t cols = 0;
        const uint32_t* data = nullptr;
        size_t data_bytes = 0;
    };
    std::vector<RawMatchEntry> raw_entries;
    raw_entries.reserve(static_cast<size_t>(nb::len(raw_fallback_rows)));
    for (size_t i = 0; i < static_cast<size_t>(nb::len(raw_fallback_rows)); ++i) {
        nb::tuple row = nb::borrow<nb::tuple>(raw_fallback_rows[i]);
        RawMatchEntry ent;
        ent.pid = nb::cast<int64_t>(row[0]);
        ent.rows = nb::cast<int64_t>(row[1]);
        ent.cols = nb::cast<int64_t>(row[2]);
        if (!row[3].is_none()) {
            nb::bytes b = nb::borrow<nb::bytes>(row[3]);
            keepalive.push_back(nb::borrow<nb::object>(row[3]));
            ent.data = reinterpret_cast<const uint32_t*>(b.c_str());
            ent.data_bytes = b.size();
        }
        raw_entries.push_back(ent);
    }

    std::vector<std::vector<double>> out_kps(n_imgs);
    std::vector<size_t> out_kp_rows(n_imgs, 0);
    std::vector<std::vector<uint8_t>> kp_finite(n_imgs);
    std::vector<uint8_t> kp_all_finite(n_imgs, 1);

    struct PairOut {
        int32_t idx1 = 0;
        int32_t idx2 = 0;
        int32_t config = 0;
        bool has_verified = false;
        int64_t raw_match_count = 0;
        bool has_F = false, has_E = false, has_H = false;
        double F[9]{}, E[9]{}, H[9]{};
        std::vector<int32_t> corr_flat;
    };
    std::vector<PairOut> out_pairs;

    {
        nb::gil_scoped_release release;

        // Decode keypoint blobs in parallel across CPU threads.
        parallel_for_chunks(kp_entries.size(), 8, [&](size_t s, size_t e, unsigned int) {
            for (size_t i = s; i < e; ++i) {
                const auto& ent = kp_entries[i];
                size_t im = static_cast<size_t>(ent.img_idx);
                size_t r = static_cast<size_t>(ent.rows);
                size_t c = static_cast<size_t>(ent.cols);
                out_kp_rows[im] = r;
                out_kps[im].resize(r * 2);
                kp_finite[im].assign(r, 1);
                bool all_fin = true;
                double* dst = out_kps[im].data();
                const float* src = ent.data;
                for (size_t k = 0; k < r; ++k) {
                    double x = static_cast<double>(src[k * c + 0]);
                    double y = static_cast<double>(src[k * c + 1]);
                    dst[2 * k + 0] = x;
                    dst[2 * k + 1] = y;
                    if (!std::isfinite(x) || !std::isfinite(y)) {
                        kp_finite[im][k] = 0;
                        all_fin = false;
                    }
                }
                kp_all_finite[im] = all_fin ? 1 : 0;
            }
        });

        std::unordered_set<int64_t> handled_pids;
        handled_pids.reserve(tvg_entries.size() * 2 + 16);

        // Decode and sanitize two_view_geometries rows in parallel, preserving order for first_pair_only=false.
        std::vector<uint8_t> tvg_keep(tvg_entries.size(), 0);
        std::vector<PairOut> tvg_parsed(tvg_entries.size());
        for (size_t i = 0; i < tvg_entries.size(); ++i) {
            const auto& ent = tvg_entries[i];
            auto [oid1, oid2] = decode_colmap_pair_id(ent.pid);
            auto it1 = img_id_to_idx.find(oid1);
            auto it2 = img_id_to_idx.find(oid2);
            if (it1 == img_id_to_idx.end() || it2 == img_id_to_idx.end() || it1->second == it2->second) {
                continue;
            }
            handled_pids.insert(ent.pid);
        }

        parallel_for_chunks(tvg_entries.size(), 64, [&](size_t s, size_t e, unsigned int) {
            for (size_t i = s; i < e; ++i) {
                const auto& ent = tvg_entries[i];
                if (ent.rows < min_num_inliers || ent.cols != 2 || !ent.data ||
                    ent.data_bytes != static_cast<size_t>(ent.rows * ent.cols) * sizeof(uint32_t)) {
                    continue;
                }
                auto [oid1, oid2] = decode_colmap_pair_id(ent.pid);
                auto it1 = img_id_to_idx.find(oid1);
                auto it2 = img_id_to_idx.find(oid2);
                if (it1 == img_id_to_idx.end() || it2 == img_id_to_idx.end()) continue;
                int32_t idx1 = it1->second;
                int32_t idx2 = it2->second;
                if (idx1 == idx2) continue;
                bool swapped = idx1 > idx2;
                if (swapped) std::swap(idx1, idx2);

                PairOut p;
                sanitize_u32_corr(
                    ent.data, static_cast<size_t>(ent.rows), swapped,
                    out_kp_rows[idx1], out_kp_rows[idx2],
                    kp_finite[idx1], kp_finite[idx2],
                    kp_all_finite[idx1] == 0, kp_all_finite[idx2] == 0,
                    p.corr_flat
                );
                int64_t clean_rows = static_cast<int64_t>(p.corr_flat.size() / 2);
                if (clean_rows < min_num_inliers) continue;

                p.idx1 = idx1;
                p.idx2 = idx2;
                p.config = ent.cfg;
                p.has_verified = true;
                auto rc_it = raw_counts.find(ent.pid);
                int64_t rc = (rc_it != raw_counts.end()) ? rc_it->second : 0;
                p.raw_match_count = std::max(rc, clean_rows);
                p.has_F = sanitize_3x3_f64(ent.f_ptr, ent.f_bytes, swapped, p.F);
                p.has_E = sanitize_3x3_f64(ent.e_ptr, ent.e_bytes, swapped, p.E);
                p.has_H = !swapped && sanitize_3x3_f64(ent.h_ptr, ent.h_bytes, false, p.H);
                tvg_parsed[i] = std::move(p);
                tvg_keep[i] = 1;
            }
        });

        out_pairs.reserve(tvg_entries.size() + raw_entries.size());
        for (size_t i = 0; i < tvg_entries.size(); ++i) {
            if (tvg_keep[i]) {
                out_pairs.push_back(std::move(tvg_parsed[i]));
                if (first_pair_only) break;
            }
        }

        if (!(first_pair_only && !out_pairs.empty()) && !raw_entries.empty()) {
            std::vector<uint8_t> raw_keep(raw_entries.size(), 0);
            std::vector<PairOut> raw_parsed(raw_entries.size());
            parallel_for_chunks(raw_entries.size(), 64, [&](size_t s, size_t e, unsigned int) {
                for (size_t i = s; i < e; ++i) {
                    const auto& ent = raw_entries[i];
                    if (handled_pids.count(ent.pid) || invalid_tvg_pids.count(ent.pid)) continue;
                    if (ent.rows < min_num_inliers || ent.cols != 2 || !ent.data ||
                        ent.data_bytes != static_cast<size_t>(ent.rows * ent.cols) * sizeof(uint32_t)) {
                        continue;
                    }
                    auto [oid1, oid2] = decode_colmap_pair_id(ent.pid);
                    auto it1 = img_id_to_idx.find(oid1);
                    auto it2 = img_id_to_idx.find(oid2);
                    if (it1 == img_id_to_idx.end() || it2 == img_id_to_idx.end()) continue;
                    int32_t idx1 = it1->second;
                    int32_t idx2 = it2->second;
                    if (idx1 == idx2) continue;
                    bool swapped = idx1 > idx2;
                    if (swapped) std::swap(idx1, idx2);

                    PairOut p;
                    sanitize_u32_corr(
                        ent.data, static_cast<size_t>(ent.rows), swapped,
                        out_kp_rows[idx1], out_kp_rows[idx2],
                        kp_finite[idx1], kp_finite[idx2],
                        kp_all_finite[idx1] == 0, kp_all_finite[idx2] == 0,
                        p.corr_flat
                    );
                    int64_t clean_rows = static_cast<int64_t>(p.corr_flat.size() / 2);
                    if (clean_rows < min_num_inliers) continue;

                    p.idx1 = idx1;
                    p.idx2 = idx2;
                    p.config = (cam_priors[idx1] && cam_priors[idx2]) ? 2 : 3;
                    p.has_verified = false;
                    p.raw_match_count = clean_rows;
                    raw_parsed[i] = std::move(p);
                    raw_keep[i] = 1;
                }
            });
            for (size_t i = 0; i < raw_entries.size(); ++i) {
                if (raw_keep[i]) {
                    out_pairs.push_back(std::move(raw_parsed[i]));
                    if (first_pair_only) break;
                }
            }
        }

        std::sort(out_pairs.begin(), out_pairs.end(), [](const PairOut& a, const PairOut& b) {
            return (a.idx1 != b.idx1) ? (a.idx1 < b.idx1) : (a.idx2 < b.idx2);
        });
    }

    nb::list kps_py;
    for (size_t i = 0; i < n_imgs; ++i) {
        size_t r = out_kp_rows[i];
        double* raw = new double[std::max<size_t>(1, r * 2)];
        if (r > 0) std::memcpy(raw, out_kps[i].data(), r * 2 * sizeof(double));
        kps_py.append(raw_to_numpy_2d(raw, r, 2));
    }

    nb::list pairs_py;
    for (const auto& p : out_pairs) {
        size_t r = p.corr_flat.size() / 2;
        int32_t* c_raw = new int32_t[std::max<size_t>(1, p.corr_flat.size())];
        if (!p.corr_flat.empty()) {
            std::memcpy(c_raw, p.corr_flat.data(), p.corr_flat.size() * sizeof(int32_t));
        }
        auto corr_arr = raw_to_numpy_2d(c_raw, r, 2);

        auto pack_3x3 = [](bool ok, const double m[9]) -> nb::object {
            if (!ok) return nb::none();
            double* raw = new double[9];
            std::memcpy(raw, m, 9 * sizeof(double));
            return nb::cast(raw_to_numpy_2d(raw, 3, 3));
        };
        pairs_py.append(nb::make_tuple(
            p.idx1, p.idx2, p.config, p.has_verified, p.raw_match_count,
            corr_arr,
            pack_3x3(p.has_F, p.F),
            pack_3x3(p.has_E, p.E),
            pack_3x3(p.has_H, p.H)
        ));
    }

    return nb::make_tuple(kps_py, pairs_py);
}

}  // namespace perf_gs_sfm
