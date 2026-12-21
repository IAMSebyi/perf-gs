// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace perf_gs_sfm {

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<1>> vec_to_numpy_1d(std::vector<T>&& vec) {
    size_t n = vec.size();
    T* raw = new T[std::max<size_t>(1, n)];
    if (n > 0) {
        std::memcpy(raw, vec.data(), n * sizeof(T));
    }
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(raw, {n}, owner);
}

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<2>> raw_to_numpy_2d(T* raw, size_t rows, size_t cols) {
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(raw, {rows, cols}, owner);
}

inline unsigned int pick_num_threads(size_t work_items, size_t min_per_thread = 256) {
    if (work_items < min_per_thread * 2) {
        return 1u;
    }
    unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0u) {
        hw = 4u;
    }
    unsigned int capped = std::min<unsigned int>(hw, 16u);
    size_t max_threads = work_items / min_per_thread;
    return static_cast<unsigned int>(std::max<size_t>(1, std::min<size_t>(capped, max_threads)));
}

template <typename Fn>
inline void parallel_for_chunks(size_t total, size_t min_per_thread, Fn&& fn) {
    unsigned int nt = pick_num_threads(total, min_per_thread);
    if (nt <= 1u || total == 0) {
        fn(size_t{0}, total, 0u);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nt - 1);
    for (unsigned int tid = 1; tid < nt; ++tid) {
        size_t s = (total * tid) / nt;
        size_t e = (total * (tid + 1)) / nt;
        workers.emplace_back([&, s, e, tid]() { fn(s, e, tid); });
    }
    fn(size_t{0}, total / nt, 0u);
    for (auto& t : workers) {
        t.join();
    }
}

struct KpView {
    const double* ptr = nullptr;
    size_t rows = 0;
    int64_t s0 = 0;
    int64_t s1 = 0;

    inline double at(size_t r, size_t c) const noexcept {
        return ptr[static_cast<int64_t>(r) * s0 + static_cast<int64_t>(c) * s1];
    }
};

struct InlView {
    const int32_t* ptr = nullptr;
    size_t rows = 0;
    int64_t s0 = 0;
    int64_t s1 = 0;

    inline int32_t at(size_t r, size_t c) const noexcept {
        return ptr[static_cast<int64_t>(r) * s0 + static_cast<int64_t>(c) * s1];
    }
};

struct PairInput {
    int32_t idx1 = 0;
    int32_t idx2 = 0;
    InlView inl;
};

struct DSU {
    std::vector<int32_t> parent;

    explicit DSU(size_t n) : parent(n) {
        std::iota(parent.begin(), parent.end(), int32_t{0});
    }

    inline int32_t find(int32_t x) noexcept {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    inline bool unite(int32_t a, int32_t b) noexcept {
        int32_t ra = find(a);
        int32_t rb = find(b);
        if (ra == rb) {
            return false;
        }
        if (ra < rb) {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
        return true;
    }
};

struct ViewSpan {
    int32_t img = 0;
    int32_t rep = 0;
    double x0 = 0.0;
    double x1 = 0.0;
    double y0 = 0.0;
    double y1 = 0.0;
};

inline auto establish_tracks_cpp(
    nb::list kp_list,
    nb::list pair_tuples,
    double thres_inconsistency_px,
    int64_t min_num_view_per_track,
    int64_t max_num_view_per_track
) {
    const size_t num_images = static_cast<size_t>(nb::len(kp_list));
    std::vector<KpView> kps(num_images);
    std::vector<nb::object> keepalive;
    keepalive.reserve(num_images + nb::len(pair_tuples));

    std::vector<int64_t> kp_offsets(num_images + 1, 0);
    for (size_t i = 0; i < num_images; ++i) {
        nb::object obj = kp_list[i];
        auto arr = nb::cast<nb::ndarray<const double, nb::ndim<2>>>(obj);
        keepalive.push_back(std::move(obj));
        kps[i].ptr = arr.data();
        kps[i].rows = arr.shape(0);
        kps[i].s0 = arr.stride(0);
        kps[i].s1 = arr.stride(1);
        kp_offsets[i + 1] = kp_offsets[i] + static_cast<int64_t>(kps[i].rows);
    }

    const size_t num_pairs = static_cast<size_t>(nb::len(pair_tuples));
    std::vector<PairInput> pairs(num_pairs);
    for (size_t i = 0; i < num_pairs; ++i) {
        nb::tuple tup = nb::borrow<nb::tuple>(pair_tuples[i]);
        pairs[i].idx1 = nb::cast<int32_t>(tup[0]);
        pairs[i].idx2 = nb::cast<int32_t>(tup[1]);
        nb::object arr_obj = tup[2];
        auto arr = nb::cast<nb::ndarray<const int32_t, nb::ndim<2>>>(arr_obj);
        keepalive.push_back(std::move(arr_obj));
        pairs[i].inl.ptr = arr.data();
        pairs[i].inl.rows = arr.shape(0);
        pairs[i].inl.s0 = arr.stride(0);
        pairs[i].inl.s1 = arr.stride(1);
    }

    const int64_t total_kp = kp_offsets.back();
    std::vector<int64_t> out_offsets(1, 0);
    std::vector<int32_t> out_imgs;
    std::vector<int32_t> out_feats;

    if (num_images == 0 || total_kp == 0 || num_pairs == 0) {
        return nb::make_tuple(
            vec_to_numpy_1d(std::move(out_offsets)),
            vec_to_numpy_1d(std::move(out_imgs)),
            vec_to_numpy_1d(std::move(out_feats))
        );
    }

    {
        nb::gil_scoped_release release;

        // Pass 1: build global edge list with finite-coordinate and bounds validation.
        size_t est_edges = 0;
        for (const auto& p : pairs) {
            est_edges += p.inl.rows;
        }
        std::vector<int64_t> edge_u_glob;
        std::vector<int64_t> edge_v_glob;
        std::vector<int32_t> pair_support;
        edge_u_glob.reserve(est_edges);
        edge_v_glob.reserve(est_edges);
        pair_support.reserve(est_edges);

        std::vector<uint8_t> touched(static_cast<size_t>(total_kp), 0);

        for (const auto& p : pairs) {
            if (p.idx1 < 0 || p.idx2 < 0 ||
                static_cast<size_t>(p.idx1) >= num_images ||
                static_cast<size_t>(p.idx2) >= num_images ||
                p.idx1 == p.idx2) {
                continue;
            }
            const auto& kp1 = kps[static_cast<size_t>(p.idx1)];
            const auto& kp2 = kps[static_cast<size_t>(p.idx2)];
            const int64_t off1 = kp_offsets[static_cast<size_t>(p.idx1)];
            const int64_t off2 = kp_offsets[static_cast<size_t>(p.idx2)];

            int32_t ok_bounds_cnt = 0;
            size_t edge_start = edge_u_glob.size();
            for (size_t r = 0; r < p.inl.rows; ++r) {
                int32_t k1 = p.inl.at(r, 0);
                int32_t k2 = p.inl.at(r, 1);
                if (k1 < 0 || static_cast<size_t>(k1) >= kp1.rows ||
                    k2 < 0 || static_cast<size_t>(k2) >= kp2.rows) {
                    continue;
                }
                ++ok_bounds_cnt;
                double x1 = kp1.at(static_cast<size_t>(k1), 0);
                double y1 = kp1.at(static_cast<size_t>(k1), 1);
                double x2 = kp2.at(static_cast<size_t>(k2), 0);
                double y2 = kp2.at(static_cast<size_t>(k2), 1);
                if (!std::isfinite(x1) || !std::isfinite(y1) ||
                    !std::isfinite(x2) || !std::isfinite(y2)) {
                    continue;
                }
                int64_t g1 = off1 + k1;
                int64_t g2 = off2 + k2;
                edge_u_glob.push_back(g1);
                edge_v_glob.push_back(g2);
                pair_support.push_back(0);
                touched[static_cast<size_t>(g1)] = 1;
                touched[static_cast<size_t>(g2)] = 1;
            }
            for (size_t e = edge_start; e < pair_support.size(); ++e) {
                pair_support[e] = ok_bounds_cnt;
            }
        }

        const size_t num_edges = edge_u_glob.size();
        if (num_edges == 0) {
            goto done_build;
        }

        // Prefix scan touched keypoints to match deterministic sorted global-id node ordering.
        std::vector<int32_t> remap(static_cast<size_t>(total_kp), -1);
        std::vector<int32_t> node_img;
        std::vector<int32_t> node_feat;
        std::vector<double> node_x;
        std::vector<double> node_y;
        {
            size_t cnt = 0;
            for (size_t i = 0; i < num_images; ++i) {
                int64_t s = kp_offsets[i];
                int64_t e = kp_offsets[i + 1];
                for (int64_t g = s; g < e; ++g) {
                    if (touched[static_cast<size_t>(g)]) {
                        ++cnt;
                    }
                }
            }
            if (cnt < static_cast<size_t>(min_num_view_per_track)) {
                goto done_build;
            }
            node_img.reserve(cnt);
            node_feat.reserve(cnt);
            node_x.reserve(cnt);
            node_y.reserve(cnt);

            int32_t next_id = 0;
            for (size_t i = 0; i < num_images; ++i) {
                int64_t s = kp_offsets[i];
                int64_t e = kp_offsets[i + 1];
                const auto& kp = kps[i];
                for (int64_t g = s; g < e; ++g) {
                    if (!touched[static_cast<size_t>(g)]) {
                        continue;
                    }
                    int32_t f = static_cast<int32_t>(g - s);
                    remap[static_cast<size_t>(g)] = next_id++;
                    node_img.push_back(static_cast<int32_t>(i));
                    node_feat.push_back(f);
                    node_x.push_back(kp.at(static_cast<size_t>(f), 0));
                    node_y.push_back(kp.at(static_cast<size_t>(f), 1));
                }
            }
        }
        std::vector<uint8_t>().swap(touched);

        const size_t num_nodes = node_img.size();
        std::vector<int32_t> u_local(num_edges);
        std::vector<int32_t> v_local(num_edges);
        std::vector<int32_t> node_deg(num_nodes, 0);
        for (size_t e = 0; e < num_edges; ++e) {
            int32_t u = remap[static_cast<size_t>(edge_u_glob[e])];
            int32_t v = remap[static_cast<size_t>(edge_v_glob[e])];
            u_local[e] = u;
            v_local[e] = v;
            node_deg[static_cast<size_t>(u)] += 1;
            node_deg[static_cast<size_t>(v)] += 1;
        }
        std::vector<int32_t>().swap(remap);
        std::vector<int64_t>().swap(edge_u_glob);
        std::vector<int64_t>().swap(edge_v_glob);

        // Connected components via iterative DSU.
        DSU dsu(num_nodes);
        for (size_t e = 0; e < num_edges; ++e) {
            dsu.unite(u_local[e], v_local[e]);
        }

        std::vector<int32_t> root_to_label(num_nodes, -1);
        std::vector<int32_t> labels(num_nodes);
        int32_t num_labels = 0;
        for (size_t i = 0; i < num_nodes; ++i) {
            int32_t r = dsu.find(static_cast<int32_t>(i));
            if (root_to_label[r] < 0) {
                root_to_label[r] = num_labels++;
            }
            labels[i] = root_to_label[r];
        }
        std::vector<int32_t>().swap(root_to_label);

        std::vector<int32_t> comp_head(static_cast<size_t>(num_labels), -1);
        std::vector<int32_t> next_node(num_nodes, -1);
        std::vector<int32_t> comp_size(static_cast<size_t>(num_labels), 0);
        for (int32_t i = static_cast<int32_t>(num_nodes) - 1; i >= 0; --i) {
            int32_t lbl = labels[static_cast<size_t>(i)];
            next_node[static_cast<size_t>(i)] = comp_head[static_cast<size_t>(lbl)];
            comp_head[static_cast<size_t>(lbl)] = i;
            comp_size[static_cast<size_t>(lbl)] += 1;
        }

        std::vector<uint8_t> conflict_free(static_cast<size_t>(num_labels), 1);
        {
            std::vector<int32_t> last_seen_comp(num_images, -1);
            for (int32_t c = 0; c < num_labels; ++c) {
                for (int32_t u = comp_head[c]; u >= 0; u = next_node[u]) {
                    int32_t im = node_img[u];
                    if (last_seen_comp[im] == c) {
                        conflict_free[c] = 0;
                        break;
                    }
                    last_seen_comp[im] = c;
                }
            }
        }

        auto append_track = [&](std::vector<int32_t>& members) {
            if (static_cast<int64_t>(members.size()) < min_num_view_per_track) {
                return;
            }
            if (static_cast<int64_t>(members.size()) > max_num_view_per_track) {
                std::partial_sort(
                    members.begin(),
                    members.begin() + static_cast<size_t>(max_num_view_per_track),
                    members.end(),
                    [&](int32_t a, int32_t b) {
                        if (node_deg[a] != node_deg[b]) {
                            return node_deg[a] > node_deg[b];
                        }
                        return node_img[a] < node_img[b];
                    }
                );
                members.resize(static_cast<size_t>(max_num_view_per_track));
            }
            std::sort(members.begin(), members.end(), [&](int32_t a, int32_t b) {
                return node_img[a] < node_img[b];
            });
            for (int32_t u : members) {
                out_imgs.push_back(node_img[u]);
                out_feats.push_back(node_feat[u]);
            }
            out_offsets.push_back(static_cast<int64_t>(out_imgs.size()));
        };

        out_imgs.reserve(num_nodes);
        out_feats.reserve(num_nodes);
        out_offsets.reserve(num_labels + 1);

        std::vector<int32_t> scratch_members;
        bool has_ambiguous = false;
        for (int32_t c = 0; c < num_labels; ++c) {
            if (!conflict_free[c]) {
                has_ambiguous = true;
                continue;
            }
            if (comp_size[c] < min_num_view_per_track) {
                continue;
            }
            scratch_members.clear();
            for (int32_t u = comp_head[c]; u >= 0; u = next_node[u]) {
                scratch_members.push_back(u);
            }
            append_track(scratch_members);
        }

        if (has_ambiguous) {
            std::vector<size_t> amb_edges;
            amb_edges.reserve(num_edges / 2 + 16);
            for (size_t e = 0; e < num_edges; ++e) {
                if (!conflict_free[labels[u_local[e]]]) {
                    amb_edges.push_back(e);
                }
            }
            const size_t n_amb = amb_edges.size();

            // Build sorted deduplicated CSR adjacency for ambiguous nodes to compute triangle support.
            std::vector<int32_t> amb_deg(num_nodes, 0);
            for (size_t e : amb_edges) {
                amb_deg[u_local[e]] += 1;
                amb_deg[v_local[e]] += 1;
            }
            std::vector<size_t> adj_off(num_nodes + 1, 0);
            for (size_t i = 0; i < num_nodes; ++i) {
                adj_off[i + 1] = adj_off[i] + static_cast<size_t>(amb_deg[i]);
            }
            std::vector<int32_t> adj_nbr(adj_off.back());
            std::vector<size_t> write_pos = adj_off;
            for (size_t e : amb_edges) {
                int32_t u = u_local[e];
                int32_t v = v_local[e];
                adj_nbr[write_pos[u]++] = v;
                adj_nbr[write_pos[v]++] = u;
            }
            std::vector<int32_t>().swap(amb_deg);
            std::vector<size_t>().swap(write_pos);

            std::vector<size_t> adj_end(num_nodes);
            parallel_for_chunks(num_nodes, 1024, [&](size_t s, size_t e, unsigned int) {
                for (size_t u = s; u < e; ++u) {
                    size_t a = adj_off[u];
                    size_t b = adj_off[u + 1];
                    if (b - a > 1) {
                        std::sort(adj_nbr.begin() + a, adj_nbr.begin() + b);
                        auto it = std::unique(adj_nbr.begin() + a, adj_nbr.begin() + b);
                        adj_end[u] = static_cast<size_t>(it - adj_nbr.begin());
                    } else {
                        adj_end[u] = b;
                    }
                }
            });

            std::vector<int32_t> tri_support(n_amb, 0);
            parallel_for_chunks(n_amb, 2048, [&](size_t s, size_t e, unsigned int) {
                for (size_t i = s; i < e; ++i) {
                    size_t orig_e = amb_edges[i];
                    int32_t u = u_local[orig_e];
                    int32_t v = v_local[orig_e];
                    size_t pu = adj_off[u], eu = adj_end[u];
                    size_t pv = adj_off[v], ev = adj_end[v];
                    int32_t common = 0;
                    while (pu < eu && pv < ev) {
                        int32_t nu = adj_nbr[pu];
                        int32_t nv = adj_nbr[pv];
                        if (nu == nv) {
                            ++common;
                            ++pu;
                            ++pv;
                        } else if (nu < nv) {
                            ++pu;
                        } else {
                            ++pv;
                        }
                    }
                    tri_support[i] = common;
                }
            });
            std::vector<size_t>().swap(adj_off);
            std::vector<size_t>().swap(adj_end);
            std::vector<int32_t>().swap(adj_nbr);

            struct AmbSortKey {
                uint64_t key;
                size_t idx;
            };
            std::vector<AmbSortKey> keys(n_amb);
            for (size_t i = 0; i < n_amb; ++i) {
                uint32_t t = static_cast<uint32_t>(std::max<int32_t>(0, tri_support[i]));
                uint32_t s = static_cast<uint32_t>(std::max<int32_t>(0, pair_support[amb_edges[i]]));
                uint64_t inv_key =
                    (static_cast<uint64_t>(0xFFFFFFFFu - t) << 32) |
                    static_cast<uint64_t>(0xFFFFFFFFu - s);
                keys[i] = AmbSortKey{inv_key, i};
            }
            std::stable_sort(keys.begin(), keys.end(), [](const AmbSortKey& a, const AmbSortKey& b) {
                return a.key < b.key;
            });
            std::vector<size_t> order(n_amb);
            for (size_t i = 0; i < n_amb; ++i) {
                order[i] = keys[i].idx;
            }
            std::vector<AmbSortKey>().swap(keys);

            const double max_sq = thres_inconsistency_px * thres_inconsistency_px;
            std::vector<int32_t> parent(num_nodes);
            std::iota(parent.begin(), parent.end(), int32_t{0});
            std::vector<uint8_t> has_tri(num_nodes, 0);
            std::vector<uint8_t> tainted(num_nodes, 0);
            std::vector<std::vector<ViewSpan>> views(num_nodes);
            std::vector<int32_t> active_roots;

            auto find_amb = [&](int32_t x) noexcept {
                while (parent[x] != x) {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            };
            auto ensure_view = [&](int32_t r) {
                auto& v = views[r];
                if (v.empty()) {
                    v.push_back(ViewSpan{node_img[r], r, node_x[r], node_x[r], node_y[r], node_y[r]});
                    active_roots.push_back(r);
                }
            };

            std::vector<ViewSpan> merged_buf;
            for (size_t idx : order) {
                size_t e = amb_edges[idx];
                int32_t ra = find_amb(u_local[e]);
                int32_t rb = find_amb(v_local[e]);
                bool tri = tri_support[idx] > 0;
                if (ra == rb) {
                    if (tri) {
                        has_tri[ra] = 1;
                    }
                    continue;
                }
                if (tainted[ra] || tainted[rb]) {
                    continue;
                }

                ensure_view(ra);
                ensure_view(rb);
                if (views[ra].size() < views[rb].size()) {
                    std::swap(ra, rb);
                }
                auto& va = views[ra];
                auto& vb = views[rb];

                bool conflict = false;
                if (vb.size() == 1) {
                    const ViewSpan& sb = vb[0];
                    auto it = std::lower_bound(
                        va.begin(), va.end(), sb.img,
                        [](const ViewSpan& a, int32_t im) { return a.img < im; }
                    );
                    if (it != va.end() && it->img == sb.img) {
                        double dx = std::max(it->x1, sb.x1) - std::min(it->x0, sb.x0);
                        double dy = std::max(it->y1, sb.y1) - std::min(it->y0, sb.y0);
                        if (dx * dx + dy * dy > max_sq) {
                            conflict = true;
                        }
                    }
                } else {
                    size_t ia = 0, ib = 0;
                    while (ia < va.size() && ib < vb.size()) {
                        if (va[ia].img == vb[ib].img) {
                            double dx = std::max(va[ia].x1, vb[ib].x1) - std::min(va[ia].x0, vb[ib].x0);
                            double dy = std::max(va[ia].y1, vb[ib].y1) - std::min(va[ia].y0, vb[ib].y0);
                            if (dx * dx + dy * dy > max_sq) {
                                conflict = true;
                                break;
                            }
                            ++ia;
                            ++ib;
                        } else if (va[ia].img < vb[ib].img) {
                            ++ia;
                        } else {
                            ++ib;
                        }
                    }
                }

                if (conflict) {
                    bool est_a = has_tri[ra] && static_cast<int64_t>(va.size()) >= min_num_view_per_track;
                    bool est_b = has_tri[rb] && static_cast<int64_t>(vb.size()) >= min_num_view_per_track;
                    bool both_mv = va.size() >= 2 && vb.size() >= 2;
                    if (!(est_a || est_b || both_mv)) {
                        tainted[ra] = 1;
                        tainted[rb] = 1;
                    }
                    continue;
                }

                if (vb.size() == 1) {
                    const ViewSpan& sb = vb[0];
                    auto it = std::lower_bound(
                        va.begin(), va.end(), sb.img,
                        [](const ViewSpan& a, int32_t im) { return a.img < im; }
                    );
                    if (it != va.end() && it->img == sb.img) {
                        if (node_deg[sb.rep] > node_deg[it->rep] ||
                            (node_deg[sb.rep] == node_deg[it->rep] && sb.rep < it->rep)) {
                            it->rep = sb.rep;
                        }
                        it->x0 = std::min(it->x0, sb.x0);
                        it->x1 = std::max(it->x1, sb.x1);
                        it->y0 = std::min(it->y0, sb.y0);
                        it->y1 = std::max(it->y1, sb.y1);
                    } else {
                        va.insert(it, sb);
                    }
                } else {
                    merged_buf.clear();
                    merged_buf.reserve(va.size() + vb.size());
                    size_t ia = 0, ib = 0;
                    while (ia < va.size() && ib < vb.size()) {
                        if (va[ia].img < vb[ib].img) {
                            merged_buf.push_back(va[ia++]);
                        } else if (vb[ib].img < va[ia].img) {
                            merged_buf.push_back(vb[ib++]);
                        } else {
                            ViewSpan m = va[ia++];
                            const ViewSpan& sb = vb[ib++];
                            if (node_deg[sb.rep] > node_deg[m.rep] ||
                                (node_deg[sb.rep] == node_deg[m.rep] && sb.rep < m.rep)) {
                                m.rep = sb.rep;
                            }
                            m.x0 = std::min(m.x0, sb.x0);
                            m.x1 = std::max(m.x1, sb.x1);
                            m.y0 = std::min(m.y0, sb.y0);
                            m.y1 = std::max(m.y1, sb.y1);
                            merged_buf.push_back(m);
                        }
                    }
                    while (ia < va.size()) merged_buf.push_back(va[ia++]);
                    while (ib < vb.size()) merged_buf.push_back(vb[ib++]);
                    va.swap(merged_buf);
                }

                parent[rb] = ra;
                std::vector<ViewSpan>().swap(vb);
                if (has_tri[rb] || tri) {
                    has_tri[ra] = 1;
                }
            }

            std::sort(active_roots.begin(), active_roots.end());
            for (int32_t r : active_roots) {
                if (tainted[r] || views[r].empty()) {
                    continue;
                }
                if (static_cast<int64_t>(views[r].size()) < min_num_view_per_track) {
                    continue;
                }
                scratch_members.clear();
                scratch_members.reserve(views[r].size());
                for (const auto& vs : views[r]) {
                    scratch_members.push_back(vs.rep);
                }
                append_track(scratch_members);
            }
        }
    }

done_build:
    return nb::make_tuple(
        vec_to_numpy_1d(std::move(out_offsets)),
        vec_to_numpy_1d(std::move(out_imgs)),
        vec_to_numpy_1d(std::move(out_feats))
    );
}

inline double compute_scene_depth_floor(
    const double* cam_c, size_t n_cams,
    const double* pts, size_t n_pts
) {
    size_t n = n_cams + n_pts;
    if (n == 0) {
        return 1e-6;
    }
    std::vector<double> xs(n), ys(n), zs(n);
    for (size_t i = 0; i < n_cams; ++i) {
        xs[i] = cam_c[3 * i + 0];
        ys[i] = cam_c[3 * i + 1];
        zs[i] = cam_c[3 * i + 2];
    }
    for (size_t i = 0; i < n_pts; ++i) {
        xs[n_cams + i] = pts[3 * i + 0];
        ys[n_cams + i] = pts[3 * i + 1];
        zs[n_cams + i] = pts[3 * i + 2];
    }
    auto median_of = [](std::vector<double>& v) -> double {
        size_t m = v.size();
        std::nth_element(v.begin(), v.begin() + m / 2, v.end());
        double hi = v[m / 2];
        if (m & 1u) {
            return hi;
        }
        double lo = *std::max_element(v.begin(), v.begin() + m / 2);
        return 0.5 * (lo + hi);
    };
    double cx = median_of(xs);
    double cy = median_of(ys);
    double cz = median_of(zs);

    std::vector<double> rads(n);
    for (size_t i = 0; i < n_cams; ++i) {
        double dx = cam_c[3 * i + 0] - cx;
        double dy = cam_c[3 * i + 1] - cy;
        double dz = cam_c[3 * i + 2] - cz;
        rads[i] = std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    for (size_t i = 0; i < n_pts; ++i) {
        double dx = pts[3 * i + 0] - cx;
        double dy = pts[3 * i + 1] - cy;
        double dz = pts[3 * i + 2] - cz;
        rads[n_cams + i] = std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    double med_r = median_of(rads);
    return std::max(1e-8, 1e-6 * std::max(med_r, 1.0));
}

inline auto filter_tracks_by_angle_cpp(
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> offsets_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> imgs_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> feats_arr,
    nb::ndarray<const double, nb::shape<-1, 3, 3>, nb::c_contig> cam_rots_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> cam_centers_arr,
    nb::list rays_list,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> pts_arr,
    double max_angle_error_deg,
    int64_t min_num_view_per_track
) {
    const size_t n_tracks = offsets_arr.shape(0) > 0 ? offsets_arr.shape(0) - 1 : 0;
    const size_t n_obs = imgs_arr.shape(0);
    const size_t n_cams = cam_centers_arr.shape(0);

    std::vector<KpView> rays(nb::len(rays_list));
    std::vector<nb::object> keepalive;
    keepalive.reserve(rays.size());
    std::vector<size_t> ray_cols(rays.size(), 3);
    for (size_t i = 0; i < rays.size(); ++i) {
        nb::object obj = rays_list[i];
        auto arr = nb::cast<nb::ndarray<const double, nb::ndim<2>>>(obj);
        keepalive.push_back(std::move(obj));
        rays[i].ptr = arr.data();
        rays[i].rows = arr.shape(0);
        rays[i].s0 = arr.stride(0);
        rays[i].s1 = arr.stride(1);
        ray_cols[i] = arr.shape(1);
    }

    const int64_t* offsets = offsets_arr.data();
    const int32_t* imgs = imgs_arr.data();
    const int32_t* feats = feats_arr.data();
    const double* cam_rots = cam_rots_arr.data();
    const double* cam_c = cam_centers_arr.data();
    const double* pts = pts_arr.data();

    std::vector<int64_t> out_offsets(1, 0);
    std::vector<int32_t> out_imgs;
    std::vector<int32_t> out_feats;
    std::vector<double> out_pts;
    int64_t num_filtered = 0;

    if (n_tracks == 0) {
        double* raw_pts = new double[3]();
        return nb::make_tuple(
            vec_to_numpy_1d(std::move(out_offsets)),
            vec_to_numpy_1d(std::move(out_imgs)),
            vec_to_numpy_1d(std::move(out_feats)),
            raw_to_numpy_2d(raw_pts, 0, 3),
            num_filtered
        );
    }

    {
        nb::gil_scoped_release release;
        const double depth_floor = compute_scene_depth_floor(cam_c, n_cams, pts, n_tracks);
        const double cos_thresh = std::cos(max_angle_error_deg * (3.14159265358979323846 / 180.0));

        std::vector<uint8_t> obs_keep(n_obs, 0);
        std::vector<uint8_t> track_keep(n_tracks, 0);
        std::vector<int64_t> filtered_per_t(n_tracks, 0);

        parallel_for_chunks(n_tracks, 512, [&](size_t s, size_t e, unsigned int) {
            for (size_t t = s; t < e; ++t) {
                int64_t os = offsets[t];
                int64_t oe = offsets[t + 1];
                double px = pts[3 * t + 0];
                double py = pts[3 * t + 1];
                double pz = pts[3 * t + 2];
                bool pt_fin = std::isfinite(px) && std::isfinite(py) && std::isfinite(pz);
                int64_t kept_t = 0;
                for (int64_t k = os; k < oe; ++k) {
                    if (!pt_fin) {
                        continue;
                    }
                    int32_t im = imgs[k];
                    int32_t ft = feats[k];
                    if (im < 0 || static_cast<size_t>(im) >= rays.size() || ft < 0 ||
                        static_cast<size_t>(ft) >= rays[im].rows || ray_cols[im] < 3) {
                        continue;
                    }
                    double rx = rays[im].at(static_cast<size_t>(ft), 0);
                    double ry = rays[im].at(static_cast<size_t>(ft), 1);
                    double rz = rays[im].at(static_cast<size_t>(ft), 2);
                    if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz)) {
                        continue;
                    }
                    double rn = std::sqrt(rx * rx + ry * ry + rz * rz);
                    if (rn <= 1e-8) {
                        continue;
                    }
                    double inv_rn = 1.0 / rn;
                    rx *= inv_rn;
                    ry *= inv_rn;
                    rz *= inv_rn;

                    const double* R = cam_rots + 9 * static_cast<size_t>(im);
                    // world_ray = R^T * cam_ray
                    double wx = R[0] * rx + R[3] * ry + R[6] * rz;
                    double wy = R[1] * rx + R[4] * ry + R[7] * rz;
                    double wz = R[2] * rx + R[5] * ry + R[8] * rz;
                    double wn = std::sqrt(wx * wx + wy * wy + wz * wz);
                    if (wn <= 1e-12) {
                        continue;
                    }
                    double inv_wn = 1.0 / wn;
                    wx *= inv_wn;
                    wy *= inv_wn;
                    wz *= inv_wn;

                    const double* C = cam_c + 3 * static_cast<size_t>(im);
                    double vx = px - C[0];
                    double vy = py - C[1];
                    double vz = pz - C[2];
                    double dist = std::sqrt(vx * vx + vy * vy + vz * vz);
                    if (!std::isfinite(dist) || dist <= depth_floor) {
                        continue;
                    }
                    double p_cam_z = R[6] * vx + R[7] * vy + R[8] * vz;
                    if (!std::isfinite(p_cam_z) || p_cam_z <= depth_floor) {
                        continue;
                    }
                    double cos_a = (wx * vx + wy * vy + wz * vz) / dist;
                    if (std::isfinite(cos_a) && cos_a >= cos_thresh) {
                        obs_keep[k] = 1;
                        ++kept_t;
                    }
                }
                filtered_per_t[t] = (oe - os) - kept_t;
                if (kept_t >= min_num_view_per_track) {
                    track_keep[t] = 1;
                }
            }
        });

        out_imgs.reserve(n_obs);
        out_feats.reserve(n_obs);
        out_offsets.reserve(n_tracks + 1);
        out_pts.reserve(n_tracks * 3);
        for (size_t t = 0; t < n_tracks; ++t) {
            num_filtered += filtered_per_t[t];
            if (!track_keep[t]) {
                continue;
            }
            int64_t os = offsets[t];
            int64_t oe = offsets[t + 1];
            for (int64_t k = os; k < oe; ++k) {
                if (obs_keep[k]) {
                    out_imgs.push_back(imgs[k]);
                    out_feats.push_back(feats[k]);
                }
            }
            out_offsets.push_back(static_cast<int64_t>(out_imgs.size()));
            out_pts.push_back(pts[3 * t + 0]);
            out_pts.push_back(pts[3 * t + 1]);
            out_pts.push_back(pts[3 * t + 2]);
        }
    }

    size_t kept_tracks = out_pts.size() / 3;
    double* raw_pts = new double[std::max<size_t>(1, kept_tracks) * 3];
    if (kept_tracks > 0) {
        std::memcpy(raw_pts, out_pts.data(), kept_tracks * 3 * sizeof(double));
    }
    return nb::make_tuple(
        vec_to_numpy_1d(std::move(out_offsets)),
        vec_to_numpy_1d(std::move(out_imgs)),
        vec_to_numpy_1d(std::move(out_feats)),
        raw_to_numpy_2d(raw_pts, kept_tracks, 3),
        num_filtered
    );
}

inline auto filter_tracks_triangulation_angle_cpp(
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> offsets_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> imgs_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> feats_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> cam_centers_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> pts_arr,
    double min_triangulation_angle_deg
) {
    const size_t n_tracks = offsets_arr.shape(0) > 0 ? offsets_arr.shape(0) - 1 : 0;
    const size_t n_cams = cam_centers_arr.shape(0);
    const int64_t* offsets = offsets_arr.data();
    const int32_t* imgs = imgs_arr.data();
    const int32_t* feats = feats_arr.data();
    const double* cam_c = cam_centers_arr.data();
    const double* pts = pts_arr.data();

    std::vector<int64_t> out_offsets(1, 0);
    std::vector<int32_t> out_imgs;
    std::vector<int32_t> out_feats;
    std::vector<double> out_pts;
    int64_t removed_tracks = 0;

    if (n_tracks == 0) {
        double* raw_pts = new double[3]();
        return nb::make_tuple(
            vec_to_numpy_1d(std::move(out_offsets)),
            vec_to_numpy_1d(std::move(out_imgs)),
            vec_to_numpy_1d(std::move(out_feats)),
            raw_to_numpy_2d(raw_pts, 0, 3),
            removed_tracks
        );
    }

    {
        nb::gil_scoped_release release;
        const double depth_floor = compute_scene_depth_floor(cam_c, n_cams, pts, n_tracks);
        const double cos_thresh = std::cos(min_triangulation_angle_deg * (3.14159265358979323846 / 180.0));
        std::vector<uint8_t> track_keep(n_tracks, 0);
        std::vector<uint8_t> obs_valid(imgs_arr.shape(0), 0);

        parallel_for_chunks(n_tracks, 512, [&](size_t s, size_t e, unsigned int) {
            std::vector<double> rx, ry, rz;
            std::vector<size_t> idx_sort;
            for (size_t t = s; t < e; ++t) {
                int64_t os = offsets[t];
                int64_t oe = offsets[t + 1];
                double px = pts[3 * t + 0];
                double py = pts[3 * t + 1];
                double pz = pts[3 * t + 2];
                if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
                    continue;
                }
                rx.clear();
                ry.clear();
                rz.clear();
                for (int64_t k = os; k < oe; ++k) {
                    const double* C = cam_c + 3 * static_cast<size_t>(imgs[k]);
                    double vx = px - C[0];
                    double vy = py - C[1];
                    double vz = pz - C[2];
                    double n = std::sqrt(vx * vx + vy * vy + vz * vz);
                    if (std::isfinite(n) && n > depth_floor) {
                        double inv_n = 1.0 / n;
                        rx.push_back(vx * inv_n);
                        ry.push_back(vy * inv_n);
                        rz.push_back(vz * inv_n);
                        obs_valid[k] = 1;
                    }
                }
                size_t nr = rx.size();
                if (nr < 2) {
                    continue;
                }
                bool ok = false;
                for (size_t i = 1; i < nr; ++i) {
                    double d = std::abs(rx[0] * rx[i] + ry[0] * ry[i] + rz[0] * rz[i]);
                    if (d <= cos_thresh) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) {
                    if (nr <= 64) {
                        for (size_t i = 1; i < nr && !ok; ++i) {
                            for (size_t j = i + 1; j < nr; ++j) {
                                double d = std::abs(rx[i] * rx[j] + ry[i] * ry[j] + rz[i] * rz[j]);
                                if (d <= cos_thresh) {
                                    ok = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        idx_sort.resize(nr - 1);
                        std::iota(idx_sort.begin(), idx_sort.end(), size_t{1});
                        size_t k_piv = std::min<size_t>(16, nr - 1);
                        std::partial_sort(idx_sort.begin(), idx_sort.begin() + k_piv, idx_sort.end(),
                            [&](size_t a, size_t b) {
                                double da = std::abs(rx[0] * rx[a] + ry[0] * ry[a] + rz[0] * rz[a]);
                                double db = std::abs(rx[0] * rx[b] + ry[0] * ry[b] + rz[0] * rz[b]);
                                return da < db;
                            });
                        for (size_t pi = 0; pi < k_piv && !ok; ++pi) {
                            size_t p = idx_sort[pi];
                            for (size_t j = 0; j < nr; ++j) {
                                double d = std::abs(rx[p] * rx[j] + ry[p] * ry[j] + rz[p] * rz[j]);
                                if (d <= cos_thresh) {
                                    ok = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                track_keep[t] = ok ? 1 : 0;
            }
        });

        out_imgs.reserve(imgs_arr.shape(0));
        out_feats.reserve(imgs_arr.shape(0));
        out_offsets.reserve(n_tracks + 1);
        out_pts.reserve(n_tracks * 3);
        for (size_t t = 0; t < n_tracks; ++t) {
            if (!track_keep[t]) {
                ++removed_tracks;
                continue;
            }
            int64_t os = offsets[t];
            int64_t oe = offsets[t + 1];
            int64_t kept_obs = 0;
            for (int64_t k = os; k < oe; ++k) {
                if (obs_valid[k]) {
                    out_imgs.push_back(imgs[k]);
                    out_feats.push_back(feats[k]);
                    ++kept_obs;
                }
            }
            if (kept_obs < 2) {
                out_imgs.resize(out_imgs.size() - static_cast<size_t>(kept_obs));
                out_feats.resize(out_feats.size() - static_cast<size_t>(kept_obs));
                ++removed_tracks;
                continue;
            }
            out_offsets.push_back(static_cast<int64_t>(out_imgs.size()));
            out_pts.push_back(pts[3 * t + 0]);
            out_pts.push_back(pts[3 * t + 1]);
            out_pts.push_back(pts[3 * t + 2]);
        }
    }

    size_t kept_tracks = out_pts.size() / 3;
    double* raw_pts = new double[std::max<size_t>(1, kept_tracks) * 3];
    if (kept_tracks > 0) {
        std::memcpy(raw_pts, out_pts.data(), kept_tracks * 3 * sizeof(double));
    }
    return nb::make_tuple(
        vec_to_numpy_1d(std::move(out_offsets)),
        vec_to_numpy_1d(std::move(out_imgs)),
        vec_to_numpy_1d(std::move(out_feats)),
        raw_to_numpy_2d(raw_pts, kept_tracks, 3),
        removed_tracks
    );
}

inline auto complete_tracks_pack_cpp(
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> pool_offsets_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> pool_imgs_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> pool_feats_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> pts_arr,
    nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig> keep_obs_arr,
    int64_t min_num_view_per_track
) {
    const size_t n_pool = pool_offsets_arr.shape(0) > 0 ? pool_offsets_arr.shape(0) - 1 : 0;
    const int64_t* offsets = pool_offsets_arr.data();
    const int32_t* imgs = pool_imgs_arr.data();
    const int32_t* feats = pool_feats_arr.data();
    const double* pts = pts_arr.data();
    const uint8_t* keep = keep_obs_arr.data();

    std::vector<int64_t> out_offsets(1, 0);
    std::vector<int32_t> out_imgs;
    std::vector<int32_t> out_feats;
    std::vector<double> out_pts;

    if (n_pool > 0) {
        nb::gil_scoped_release release;
        out_offsets.reserve(n_pool + 1);
        out_imgs.reserve(pool_imgs_arr.shape(0));
        out_feats.reserve(pool_imgs_arr.shape(0));
        out_pts.reserve(n_pool * 3);

        for (size_t t = 0; t < n_pool; ++t) {
            int64_t os = offsets[t];
            int64_t oe = offsets[t + 1];
            int64_t cnt = 0;
            for (int64_t k = os; k < oe; ++k) {
                cnt += (keep[k] != 0) ? 1 : 0;
            }
            if (cnt < min_num_view_per_track) {
                continue;
            }
            for (int64_t k = os; k < oe; ++k) {
                if (keep[k] != 0) {
                    out_imgs.push_back(imgs[k]);
                    out_feats.push_back(feats[k]);
                }
            }
            out_offsets.push_back(static_cast<int64_t>(out_imgs.size()));
            out_pts.push_back(pts[3 * t + 0]);
            out_pts.push_back(pts[3 * t + 1]);
            out_pts.push_back(pts[3 * t + 2]);
        }
    }

    size_t kept_tracks = out_pts.size() / 3;
    double* raw_pts = new double[std::max<size_t>(1, kept_tracks) * 3];
    if (kept_tracks > 0) {
        std::memcpy(raw_pts, out_pts.data(), kept_tracks * 3 * sizeof(double));
    }
    return nb::make_tuple(
        vec_to_numpy_1d(std::move(out_offsets)),
        vec_to_numpy_1d(std::move(out_imgs)),
        vec_to_numpy_1d(std::move(out_feats)),
        raw_to_numpy_2d(raw_pts, kept_tracks, 3)
    );
}

inline auto build_observation_csr_cpp(
    int64_t num_cameras,
    int64_t num_points,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> cam_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> pt_arr
) {
    const size_t num_obs = cam_arr.shape(0);
    const int64_t* cam_in = cam_arr.data();
    const int64_t* pt_in = pt_arr.data();

    std::vector<int64_t> perm(num_obs);
    std::vector<int64_t> inv_perm(num_obs);
    std::vector<uint32_t> sorted_cam(num_obs);
    std::vector<uint32_t> sorted_pt(num_obs);
    std::vector<uint32_t> pt_offsets(static_cast<size_t>(num_points) + 1, 0);
    std::vector<uint32_t> cam_offsets(static_cast<size_t>(num_cameras) + 1, 0);
    std::vector<uint32_t> cam_obs_indices(num_obs);
    int64_t anchor_cam = 0;

    {
        nb::gil_scoped_release release;
        std::vector<uint32_t> pt_cnt(static_cast<size_t>(num_points), 0);
        std::vector<uint32_t> cam_cnt(static_cast<size_t>(num_cameras), 0);
        for (size_t k = 0; k < num_obs; ++k) {
            pt_cnt[static_cast<size_t>(pt_in[k])] += 1u;
            cam_cnt[static_cast<size_t>(cam_in[k])] += 1u;
        }
        for (size_t p = 0; p < static_cast<size_t>(num_points); ++p) {
            pt_offsets[p + 1] = pt_offsets[p] + pt_cnt[p];
        }
        for (size_t c = 0; c < static_cast<size_t>(num_cameras); ++c) {
            cam_offsets[c + 1] = cam_offsets[c] + cam_cnt[c];
        }
        uint32_t max_c = 0;
        for (size_t c = 0; c < static_cast<size_t>(num_cameras); ++c) {
            if (cam_cnt[c] > max_c) {
                max_c = cam_cnt[c];
                anchor_cam = static_cast<int64_t>(c);
            }
        }

        // Bucket by pt_idx, then sort within each point's slice by (cam_idx, orig_idx) for exact lexsort parity.
        std::vector<uint32_t> cursor = pt_offsets;
        for (size_t k = 0; k < num_obs; ++k) {
            size_t p = static_cast<size_t>(pt_in[k]);
            perm[cursor[p]++] = static_cast<int64_t>(k);
        }
        for (size_t p = 0; p < static_cast<size_t>(num_points); ++p) {
            uint32_t s = pt_offsets[p];
            uint32_t e = pt_offsets[p + 1];
            if (e - s > 1) {
                std::sort(perm.begin() + s, perm.begin() + e, [&](int64_t a, int64_t b) {
                    int64_t ca = cam_in[a];
                    int64_t cb = cam_in[b];
                    return (ca != cb) ? (ca < cb) : (a < b);
                });
            }
        }

        std::vector<uint32_t> cam_cursor = cam_offsets;
        for (size_t i = 0; i < num_obs; ++i) {
            int64_t orig = perm[i];
            inv_perm[static_cast<size_t>(orig)] = static_cast<int64_t>(i);
            uint32_t c = static_cast<uint32_t>(cam_in[orig]);
            sorted_cam[i] = c;
            sorted_pt[i] = static_cast<uint32_t>(pt_in[orig]);
            cam_obs_indices[cam_cursor[c]++] = static_cast<uint32_t>(i);
        }
    }

    return nb::make_tuple(
        anchor_cam,
        vec_to_numpy_1d(std::move(perm)),
        vec_to_numpy_1d(std::move(inv_perm)),
        vec_to_numpy_1d(std::move(sorted_cam)),
        vec_to_numpy_1d(std::move(sorted_pt)),
        vec_to_numpy_1d(std::move(pt_offsets)),
        vec_to_numpy_1d(std::move(cam_offsets)),
        vec_to_numpy_1d(std::move(cam_obs_indices))
    );
}

inline auto find_observation_components_cpp(
    int64_t num_cameras,
    int64_t num_points,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> cam_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> pt_arr
) {
    const size_t nc = static_cast<size_t>(num_cameras);
    const size_t np_cnt = static_cast<size_t>(num_points);
    const size_t n_obs = cam_arr.shape(0);
    const int64_t* cams = cam_arr.data();
    const int64_t* pts = pt_arr.data();

    std::vector<int32_t> cam_comp(nc, -1);
    std::vector<int32_t> pt_comp(np_cnt, -1);
    std::vector<int64_t> anchors;
    int64_t n_comps = 0;

    {
        nb::gil_scoped_release release;
        DSU dsu(nc + np_cnt);
        std::vector<int64_t> cam_deg(nc, 0);
        std::vector<int64_t> pt_deg(np_cnt, 0);
        for (size_t k = 0; k < n_obs; ++k) {
            int64_t c = cams[k];
            int64_t p = pts[k];
            cam_deg[c] += 1;
            pt_deg[p] += 1;
            dsu.unite(static_cast<int32_t>(c), static_cast<int32_t>(nc + p));
        }

        std::vector<int32_t> root_to_raw(nc + np_cnt, -1);
        std::vector<int64_t> raw_obs;
        std::vector<size_t> raw_first_cam;
        std::vector<int32_t> cam_raw_lbl(nc);

        for (size_t c = 0; c < nc; ++c) {
            int32_t r = dsu.find(static_cast<int32_t>(c));
            int32_t lbl = root_to_raw[r];
            if (lbl < 0) {
                lbl = static_cast<int32_t>(raw_obs.size());
                root_to_raw[r] = lbl;
                raw_obs.push_back(0);
                raw_first_cam.push_back(c);
            }
            cam_raw_lbl[c] = lbl;
            raw_obs[lbl] += cam_deg[c];
        }

        n_comps = static_cast<int64_t>(raw_obs.size());
        std::vector<int32_t> ranking(static_cast<size_t>(n_comps));
        std::iota(ranking.begin(), ranking.end(), int32_t{0});
        std::sort(ranking.begin(), ranking.end(), [&](int32_t a, int32_t b) {
            if (raw_obs[a] != raw_obs[b]) {
                return raw_obs[a] > raw_obs[b];
            }
            return raw_first_cam[a] < raw_first_cam[b];
        });

        std::vector<int32_t> raw_to_id(static_cast<size_t>(n_comps));
        for (int32_t i = 0; i < static_cast<int32_t>(n_comps); ++i) {
            raw_to_id[ranking[i]] = i;
        }

        anchors.assign(static_cast<size_t>(n_comps), -1);
        std::vector<int64_t> best_deg(static_cast<size_t>(n_comps), -1);
        for (size_t c = 0; c < nc; ++c) {
            int32_t cid = raw_to_id[cam_raw_lbl[c]];
            cam_comp[c] = cid;
            if (cam_deg[c] > best_deg[cid]) {
                best_deg[cid] = cam_deg[c];
                anchors[cid] = static_cast<int64_t>(c);
            }
        }
        for (size_t p = 0; p < np_cnt; ++p) {
            if (pt_deg[p] > 0) {
                int32_t r = dsu.find(static_cast<int32_t>(nc + p));
                int32_t raw_lbl = root_to_raw[r];
                pt_comp[p] = (raw_lbl >= 0) ? raw_to_id[raw_lbl] : -1;
            }
        }
    }

    return nb::make_tuple(
        n_comps,
        vec_to_numpy_1d(std::move(cam_comp)),
        vec_to_numpy_1d(std::move(pt_comp)),
        vec_to_numpy_1d(std::move(anchors))
    );
}

inline auto optimize_track_midpoint_rays_cpp(
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> group_ids_arr,
    int64_t n_groups,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> world_rays_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> cam_centers_arr,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> weights_arr
) {
    const size_t n_obs = group_ids_arr.shape(0);
    const size_t ng = static_cast<size_t>(std::max<int64_t>(0, n_groups));
    const int64_t* gids = group_ids_arr.data();
    const double* rays = world_rays_arr.data();
    const double* ctrs = cam_centers_arr.data();
    const double* wts = weights_arr.data();

    double* out_pts = new double[std::max<size_t>(1, ng) * 3]();
    std::vector<uint8_t> out_ok(ng, 0);

    if (ng > 0 && n_obs > 0) {
        nb::gil_scoped_release release;
        // Accumulate around first observation center per group for numerical stability.
        std::vector<Eigen::Vector3d> origin(ng, Eigen::Vector3d::Zero());
        std::vector<uint8_t> has_origin(ng, 0);
        for (size_t k = 0; k < n_obs; ++k) {
            int64_t g = gids[k];
            if (!has_origin[g] && wts[k] > 0.0) {
                origin[g] = Eigen::Vector3d(ctrs[3 * k], ctrs[3 * k + 1], ctrs[3 * k + 2]);
                has_origin[g] = 1;
            }
        }
        std::vector<Eigen::Matrix3d> A(ng, Eigen::Matrix3d::Zero());
        std::vector<Eigen::Vector3d> b(ng, Eigen::Vector3d::Zero());
        for (size_t k = 0; k < n_obs; ++k) {
            double w = wts[k];
            if (!(w > 0.0)) {
                continue;
            }
            int64_t g = gids[k];
            Eigen::Vector3d r(rays[3 * k], rays[3 * k + 1], rays[3 * k + 2]);
            Eigen::Matrix3d P = Eigen::Matrix3d::Identity() - r * r.transpose();
            Eigen::Vector3d c_rel = Eigen::Vector3d(ctrs[3 * k], ctrs[3 * k + 1], ctrs[3 * k + 2]) - origin[g];
            A[g].noalias() += w * P;
            b[g].noalias() += w * (P * c_rel);
        }

        parallel_for_chunks(ng, 256, [&](size_t s, size_t e, unsigned int) {
            for (size_t g = s; g < e; ++g) {
                if (!has_origin[g]) {
                    continue;
                }
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(A[g]);
                if (es.info() != Eigen::Success) {
                    continue;
                }
                auto ev = es.eigenvalues();
                if (ev.minCoeff() <= 1e-5) {
                    continue;
                }
                Eigen::Vector3d x_rel = A[g].ldlt().solve(b[g]);
                if (!x_rel.allFinite()) {
                    continue;
                }
                Eigen::Vector3d x = x_rel + origin[g];
                if (!x.allFinite()) {
                    continue;
                }
                out_pts[3 * g + 0] = x(0);
                out_pts[3 * g + 1] = x(1);
                out_pts[3 * g + 2] = x(2);
                out_ok[g] = 1;
            }
        });
        std::vector<int32_t> pos_cnt(ng, 0);
        for (size_t k = 0; k < n_obs; ++k) {
            int64_t g = gids[k];
            if (!out_ok[g]) {
                continue;
            }
            double dx = out_pts[3 * g + 0] - ctrs[3 * k + 0];
            double dy = out_pts[3 * g + 1] - ctrs[3 * k + 1];
            double dz = out_pts[3 * g + 2] - ctrs[3 * k + 2];
            double chord_dot = dx * rays[3 * k + 0] + dy * rays[3 * k + 1] + dz * rays[3 * k + 2];
            if (chord_dot > 1e-5) {
                pos_cnt[g] += 1;
            }
        }
        for (size_t g = 0; g < ng; ++g) {
            if (pos_cnt[g] < 2) {
                out_ok[g] = 0;
            }
        }
    }

    return nb::make_tuple(
        raw_to_numpy_2d(out_pts, ng, 3),
        vec_to_numpy_1d(std::move(out_ok))
    );
}

inline auto compact_supported_views_and_tracks_cpp(
    int64_t num_images,
    nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig> reg_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> offsets_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> imgs_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> feats_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> pts_arr,
    int64_t min_view_observations,
    int64_t min_num_view_per_track
) {
    const size_t n_imgs = static_cast<size_t>(num_images);
    const size_t n_tracks = offsets_arr.shape(0) > 0 ? offsets_arr.shape(0) - 1 : 0;
    const size_t n_obs = imgs_arr.shape(0);

    const int64_t* off_in = offsets_arr.data();
    const int32_t* img_in = imgs_arr.data();
    const int32_t* feat_in = feats_arr.data();
    const double* pts_in = pts_arr.data();

    std::vector<uint8_t> reg(reg_arr.data(), reg_arr.data() + n_imgs);
    std::vector<int64_t> out_offsets(1, 0);
    std::vector<int32_t> out_imgs;
    std::vector<int32_t> out_feats;
    std::vector<double> out_pts;

    if (n_imgs > 0 && n_tracks > 0 && n_obs > 0) {
        nb::gil_scoped_release release;
        const int64_t min_obs = std::max<int64_t>(1, min_view_observations);
        const int64_t min_tv = std::max<int64_t>(2, min_num_view_per_track);

        std::vector<uint8_t> track_keep(n_tracks, 1);
        std::vector<uint8_t> obs_keep(n_obs, 1);
        std::vector<int64_t> img_obs_cnt(n_imgs, 0);

        auto prune_fixpoint = [&]() {
            for (;;) {
                std::fill(img_obs_cnt.begin(), img_obs_cnt.end(), 0);
                for (size_t t = 0; t < n_tracks; ++t) {
                    if (!track_keep[t]) continue;
                    int64_t os = off_in[t], oe = off_in[t + 1];
                    int64_t cnt = 0;
                    for (int64_t k = os; k < oe; ++k) {
                        if (obs_keep[k] && reg[static_cast<size_t>(img_in[k])]) {
                            ++cnt;
                        } else {
                            obs_keep[k] = 0;
                        }
                    }
                    if (cnt < min_tv) {
                        track_keep[t] = 0;
                        for (int64_t k = os; k < oe; ++k) obs_keep[k] = 0;
                    } else {
                        for (int64_t k = os; k < oe; ++k) {
                            if (obs_keep[k]) img_obs_cnt[static_cast<size_t>(img_in[k])] += 1;
                        }
                    }
                }
                bool dropped = false;
                for (size_t i = 0; i < n_imgs; ++i) {
                    if (reg[i] && img_obs_cnt[i] < min_obs) {
                        reg[i] = 0;
                        dropped = true;
                    }
                }
                if (!dropped) break;
            }
        };

        prune_fixpoint();

        bool any_reg = false;
        for (uint8_t r : reg) if (r) { any_reg = true; break; }
        bool any_trk = false;
        for (uint8_t k : track_keep) if (k) { any_trk = true; break; }

        if (!any_reg || !any_trk) {
            std::fill(reg.begin(), reg.end(), 0);
        } else {
            // Find largest connected bipartite (image, track) island.
            DSU dsu(n_imgs + n_tracks);
            std::fill(img_obs_cnt.begin(), img_obs_cnt.end(), 0);
            for (size_t t = 0; t < n_tracks; ++t) {
                if (!track_keep[t]) continue;
                int32_t tn = static_cast<int32_t>(n_imgs + t);
                int64_t os = off_in[t], oe = off_in[t + 1];
                for (int64_t k = os; k < oe; ++k) {
                    if (obs_keep[k]) {
                        int32_t im = img_in[k];
                        img_obs_cnt[static_cast<size_t>(im)] += 1;
                        dsu.unite(im, tn);
                    }
                }
            }
            std::vector<int32_t> comp_id(n_imgs, -1);
            std::vector<int64_t> comp_views;
            std::vector<int64_t> comp_obs;
            std::vector<int64_t> comp_first;
            std::vector<int32_t> root_map(n_imgs + n_tracks, -1);
            for (size_t i = 0; i < n_imgs; ++i) {
                if (!reg[i]) continue;
                int32_t r = dsu.find(static_cast<int32_t>(i));
                int32_t cid = root_map[r];
                if (cid < 0) {
                    cid = static_cast<int32_t>(comp_views.size());
                    root_map[r] = cid;
                    comp_views.push_back(0);
                    comp_obs.push_back(0);
                    comp_first.push_back(static_cast<int64_t>(i));
                }
                comp_id[i] = cid;
                comp_views[cid] += 1;
                comp_obs[cid] += img_obs_cnt[i];
            }
            int32_t best_c = 0;
            for (int32_t c = 1; c < static_cast<int32_t>(comp_views.size()); ++c) {
                if (comp_views[c] != comp_views[best_c] ? comp_views[c] > comp_views[best_c] :
                    (comp_obs[c] != comp_obs[best_c] ? comp_obs[c] > comp_obs[best_c] :
                     comp_first[c] < comp_first[best_c])) {
                    best_c = c;
                }
            }
            bool changed = false;
            for (size_t i = 0; i < n_imgs; ++i) {
                uint8_t keep_i = (reg[i] && comp_id[i] == best_c) ? 1 : 0;
                if (keep_i != reg[i]) {
                    reg[i] = keep_i;
                    changed = true;
                }
            }
            if (changed) {
                prune_fixpoint();
            }

            out_imgs.reserve(n_obs);
            out_feats.reserve(n_obs);
            out_offsets.reserve(n_tracks + 1);
            out_pts.reserve(n_tracks * 3);
            for (size_t t = 0; t < n_tracks; ++t) {
                if (!track_keep[t]) continue;
                int64_t os = off_in[t], oe = off_in[t + 1];
                for (int64_t k = os; k < oe; ++k) {
                    if (obs_keep[k]) {
                        out_imgs.push_back(img_in[k]);
                        out_feats.push_back(feat_in[k]);
                    }
                }
                out_offsets.push_back(static_cast<int64_t>(out_imgs.size()));
                out_pts.push_back(pts_in[3 * t + 0]);
                out_pts.push_back(pts_in[3 * t + 1]);
                out_pts.push_back(pts_in[3 * t + 2]);
            }
        }
    }

    size_t kept_t = out_pts.size() / 3;
    double* raw_pts = new double[std::max<size_t>(1, kept_t) * 3];
    if (kept_t > 0) std::memcpy(raw_pts, out_pts.data(), kept_t * 3 * sizeof(double));
    return nb::make_tuple(
        vec_to_numpy_1d(std::move(reg)),
        vec_to_numpy_1d(std::move(out_offsets)),
        vec_to_numpy_1d(std::move(out_imgs)),
        vec_to_numpy_1d(std::move(out_feats)),
        raw_to_numpy_2d(raw_pts, kept_t, 3)
    );
}

inline auto complete_tracks_prepare_cpp(
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> pool_off_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> pool_imgs_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> pool_feats_arr,
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> surv_off_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> surv_imgs_arr,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> surv_feats_arr,
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig> surv_pts_arr,
    nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> pool_norm_arr,
    nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig> obs_ok_arr,
    nb::ndarray<const double, nb::shape<-1, 3, 3>, nb::c_contig> cam_rots_arr
) {
    const size_t n_pool = pool_off_arr.shape(0) > 0 ? pool_off_arr.shape(0) - 1 : 0;
    const size_t n_surv = surv_off_arr.shape(0) > 0 ? surv_off_arr.shape(0) - 1 : 0;
    const size_t n_pool_obs = pool_imgs_arr.shape(0);

    const int64_t* pool_off = pool_off_arr.data();
    const int32_t* pool_imgs = pool_imgs_arr.data();
    const int32_t* pool_feats = pool_feats_arr.data();
    const int64_t* surv_off = surv_off_arr.data();
    const int32_t* surv_imgs = surv_imgs_arr.data();
    const int32_t* surv_feats = surv_feats_arr.data();
    const double* surv_pts = surv_pts_arr.data();
    const double* p_norm = pool_norm_arr.data();
    const uint8_t* obs_ok = obs_ok_arr.data();
    const double* rots = cam_rots_arr.data();

    double* init_pts = new double[std::max<size_t>(1, n_pool) * 3]();
    std::vector<uint8_t> is_survivor(n_pool, 0);
    double* world_rays = new double[std::max<size_t>(1, n_pool_obs) * 3]();

    if (n_pool > 0 && n_pool_obs > 0) {
        nb::gil_scoped_release release;
        // Open-addressed hash table from first observation (img, feat) -> surviving track idx.
        size_t cap = 8;
        while (cap < n_surv * 2 + 8) cap <<= 1;
        const uint64_t kEmpty = std::numeric_limits<uint64_t>::max();
        std::vector<uint64_t> ht_keys(cap, kEmpty);
        std::vector<uint32_t> ht_vals(cap, 0);
        const size_t mask = cap - 1;
        auto hash_u64 = [](uint64_t x) noexcept {
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            return x;
        };

        for (size_t s = 0; s < n_surv; ++s) {
            int64_t os = surv_off[s];
            int64_t oe = surv_off[s + 1];
            if (os >= oe) continue;
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(surv_imgs[os])) << 32) |
                           static_cast<uint64_t>(static_cast<uint32_t>(surv_feats[os]));
            size_t slot = static_cast<size_t>(hash_u64(key)) & mask;
            while (ht_keys[slot] != kEmpty) slot = (slot + 1) & mask;
            ht_keys[slot] = key;
            ht_vals[slot] = static_cast<uint32_t>(s);
        }

        parallel_for_chunks(n_pool, 1024, [&](size_t ps, size_t pe, unsigned int) {
            for (size_t p = ps; p < pe; ++p) {
                int64_t os = pool_off[p], oe = pool_off[p + 1];
                bool matched = false;
                uint32_t s_idx = 0;
                if (n_surv > 0) {
                    for (int64_t k = os; k < oe; ++k) {
                        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(pool_imgs[k])) << 32) |
                                       static_cast<uint64_t>(static_cast<uint32_t>(pool_feats[k]));
                        size_t slot = static_cast<size_t>(hash_u64(key)) & mask;
                        while (ht_keys[slot] != kEmpty) {
                            if (ht_keys[slot] == key) {
                                matched = true;
                                s_idx = ht_vals[slot];
                                break;
                            }
                            slot = (slot + 1) & mask;
                        }
                        if (matched) break;
                    }
                }
                if (matched) {
                    is_survivor[p] = 1;
                    init_pts[3 * p + 0] = surv_pts[3 * s_idx + 0];
                    init_pts[3 * p + 1] = surv_pts[3 * s_idx + 1];
                    init_pts[3 * p + 2] = surv_pts[3 * s_idx + 2];
                } else {
                    for (int64_t k = os; k < oe; ++k) {
                        if (!obs_ok[k]) continue;
                        double u = p_norm[2 * k + 0];
                        double v = p_norm[2 * k + 1];
                        double inv_n = 1.0 / std::sqrt(u * u + v * v + 1.0);
                        double cx = u * inv_n, cy = v * inv_n, cz = inv_n;
                        const double* R = rots + 9 * static_cast<size_t>(pool_imgs[k]);
                        world_rays[3 * k + 0] = R[0] * cx + R[3] * cy + R[6] * cz;
                        world_rays[3 * k + 1] = R[1] * cx + R[4] * cy + R[7] * cz;
                        world_rays[3 * k + 2] = R[2] * cx + R[5] * cy + R[8] * cz;
                    }
                }
            }
        });
    }

    return nb::make_tuple(
        raw_to_numpy_2d(init_pts, n_pool, 3),
        vec_to_numpy_1d(std::move(is_survivor)),
        raw_to_numpy_2d(world_rays, n_pool_obs, 3)
    );
}

}  // namespace perf_gs_sfm
