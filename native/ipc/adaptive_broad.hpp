#pragma once

#include <ipc/broad_phase/lbvh.hpp>
#include <ipc/candidates/candidates.hpp>
#include <ipc/ccd/tight_inclusion_ccd.hpp>
#include <ipc/collision_mesh.hpp>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/parallel_for.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <vector>

namespace ktf {
// The Toolkit still traverses the trees and applies the mesh adjacency filter.
// This instance belongs to a single IPC scene and is only written before a query.
class AdaptiveBroad final : public ipc::LBVH {
    using ConstPoints = Eigen::ConstRef<Eigen::MatrixXd>;
    using ConstIndices = Eigen::ConstRef<Eigen::MatrixXi>;
    using Levels = std::vector<std::vector<size_t>>;
    struct Bounds {
        Eigen::Array3d min0, max0, min1, max1;
    };
    struct Stream {
        const ipc::CollisionMesh& mesh;
        const Eigen::MatrixXd& start;
        const Eigen::MatrixXd& end;
        std::atomic<double> alpha{1.0};
        tbb::enumerable_thread_specific<std::array<uint64_t, 2>> counts{
            [] { return std::array<uint64_t, 2>{}; }};

        // KTF-INVARIANT: keep the Toolkit 1.6.1 minimum-TOI reduction and
        // narrow-phase defaults. Only the lifetime of each candidate changes.
        void reduce_toi(const ipc::CollisionStencil& pair)
        {
            const double tmax = alpha.load(std::memory_order_relaxed);
            double toi = std::numeric_limits<double>::infinity();
            if (pair.ccd(pair.dof(start, mesh.edges(), mesh.faces()),
                         pair.dof(end, mesh.edges(), mesh.faces()), toi, 0., tmax)) {
                double previous = alpha.load(std::memory_order_relaxed);
                while (toi < previous && !alpha.compare_exchange_weak(
                           previous, toi, std::memory_order_relaxed)) {}
            }
        }

        void test(const ipc::CollisionStencil& pair, size_t kind)
        {
            ++counts.local()[kind];
            reduce_toi(pair);
        }
    };
    Stream* stream = nullptr;
    using Pair = std::array<uint32_t, 2>;
    struct PairBuffer {
        std::vector<Pair> pairs;
        size_t last_capacity = 0;
    };
    using Buckets = std::array<PairBuffer, 2>;
    mutable tbb::enumerable_thread_specific<Buckets> packed;
    struct Chunk {
        const Pair* pairs;
        size_t size;
        bool edge_edge;
    };
    std::vector<Chunk> packed_chunks;
    bool write_packed = false;
    Levels vertex_levels, edge_levels, face_levels;
    Eigen::MatrixXd reference, reference_end;
    const int* reference_edges = nullptr;
    const int* reference_faces = nullptr;
    Eigen::Index reference_edge_count = 0, reference_face_count = 0;
    double motion_limit_sq = 0;
    unsigned refits_since_build = 0;
    std::vector<Bounds> swept_vertices, swept_edges, swept_faces;
    std::vector<Eigen::Array3d> initial_edges, initial_faces;
    bool filtering = false;
    static constexpr auto f32_max = std::numeric_limits<float>::infinity();

    template<class F>
    static void for_each(size_t n, F&& func)
    {
        tbb::parallel_for(tbb::blocked_range<size_t>(0, n, 512), [&](const auto& range) {
            for (size_t i = range.begin(); i < range.end(); ++i) {
                func(i);
            }
        });
    }

    static void level_nodes(const Nodes& nodes, size_t index, size_t depth, Levels& levels)
    {
        if (nodes[index].is_leaf()) {
            return;
        }
        if (depth == levels.size()) {
            levels.emplace_back();
        }
        levels[depth].push_back(index);
        level_nodes(nodes, nodes[index].left, depth + 1, levels);
        level_nodes(nodes, nodes[index].right, depth + 1, levels);
    }

    static void cache(const Nodes& nodes, Levels& levels)
    {
        for (auto& level : levels) {
            level.clear();
        }
        if (!nodes.empty()) {
            level_nodes(nodes, 0, 0, levels);
        }
    }

    static void refit(Nodes& nodes, const ipc::AABBs& boxes, const Levels& levels)
    {
        if (boxes.empty()) {
            return;
        }
        for_each(boxes.size(), [&](size_t leaf) {
            auto& node = nodes[boxes.size() - 1 + leaf];
            const auto& box = boxes[node.primitive_id];
            // Match the outward f64-to-f32 rounding in IPC Toolkit's LBVH.
            node.aabb_min = box.min.unaryExpr([](double val) { return std::nextafter(float(val), -f32_max); });
            node.aabb_max = box.max.unaryExpr([](double val) { return std::nextafter(float(val), f32_max); });
        });
        for (auto level = levels.rbegin(); level != levels.rend(); ++level) {
            const auto update = [&](size_t index) {
                auto& node = nodes[(*level)[index]];
                node.aabb_min = nodes[node.left].aabb_min.min(nodes[node.right].aabb_min);
                node.aabb_max = nodes[node.left].aabb_max.max(nodes[node.right].aabb_max);
            };
            if (level->size() >= 512) {
                for_each(level->size(), update);
            } else {
                for (size_t i = 0; i < level->size(); ++i) {
                    update(i);
                }
            }
        }
    }

    bool can_refit(ConstPoints start, ConstIndices edges, ConstIndices faces) const
    {
        return enable_refit && start.cols() == 3 && start.rows() > 0
            && reference_edges == edges.data() && reference_faces == faces.data()
            && reference_edge_count == edges.rows() && reference_face_count == faces.rows()
            && start.rows() == reference.rows() && refits_since_build < 16
            && (start - reference).rowwise().squaredNorm().maxCoeff() <= motion_limit_sq;
    }

    void refit_boxes(ConstIndices edges, ConstIndices faces)
    {
        ipc::BroadPhase::build(edges, faces);
        refit(vertex_bvh, vertex_boxes, vertex_levels);
        refit(edge_bvh, edge_boxes, edge_levels);
        refit(face_bvh, face_boxes, face_levels);
        vertex_boxes.clear();
        edge_boxes.clear();
        face_boxes.clear();
        ++refits_since_build;
    }

    void remember_tree(ConstPoints start, ConstIndices edges, ConstIndices faces)
    {
        cache(vertex_bvh, vertex_levels);
        cache(edge_bvh, edge_levels);
        cache(face_bvh, face_levels);
        reference = start;
        reference_edges = edges.data();
        reference_faces = faces.data();
        reference_edge_count = edges.rows();
        reference_face_count = faces.rows();
        refits_since_build = 0;
        motion_limit_sq = 0.001225 * (start.colwise().maxCoeff() - start.colwise().minCoeff()).squaredNorm();
    }

    static void unite(Bounds& a, const Bounds& b)
    {
        a.min0 = a.min0.min(b.min0);
        a.max0 = a.max0.max(b.max0);
        a.min1 = a.min1.min(b.min1);
        a.max1 = a.max1.max(b.max1);
    }

    template<class Points>
    void prepare(const Points& topology, std::vector<Bounds>& output, std::vector<Eigen::Array3d>& initial)
    {
        output.resize(topology.rows());
        initial.resize(topology.rows());
        for_each(output.size(), [&](size_t i) {
            auto box = swept_vertices[topology(i, 0)];
            initial[i] = box.min0;
            for (Eigen::Index j = 1; j < topology.cols(); ++j) {
                unite(box, swept_vertices[topology(i, j)]);
            }
            output[i] = box;
        });
    }

    static bool definitely_separated(const Bounds& a, const Bounds& b,
                                     const Eigen::Array3d& a0, const Eigen::Array3d& b0)
    {
        // A minimum/maximum over linear vertex paths lies outside the
        // interpolation of the corresponding endpoint extrema. A positive
        // oriented gap at both ends is therefore a lower bound for every t.
        const double gap = (b.min0 - a.max0).min(b.min1 - a.max1)
            .max((a.min0 - b.max0).min(a.min1 - b.max1)).maxCoeff();
        if (!(gap > 0.0)) {
            return false;
        }
        // Initial point-to-point distance upper-bounds the true initial gap.
        // Retain a 25% band around it, wider than Toolkit 1.6.1's 20% effective
        // minimum distance at dmin=0, plus a scale-aware roundoff guard.
        const double extent = std::max({a.min0.abs().maxCoeff(), a.max0.abs().maxCoeff(),
            a.min1.abs().maxCoeff(), a.max1.abs().maxCoeff(), b.min0.abs().maxCoeff(),
            b.max0.abs().maxCoeff(), b.min1.abs().maxCoeff(), b.max1.abs().maxCoeff(), 1.0});
        const double guarded = gap - 1e-10 * extent
            - 2 * ipc::TightInclusionCCD::DEFAULT_TOLERANCE;
        // Toolkit also clamps its effective distance to 1e-4 at zero thickness.
        return guarded > 1e-4
            || (guarded > 0 && guarded * guarded > 0.0625 * (a0 - b0).square().sum());
    }

public:
    struct SweepResult {
        double alpha;
        uint64_t ee = 0, vf = 0;
    };
    struct PackedStats {
        uint64_t ee = 0, vf = 0, bytes = 0, growths = 0;
    };

    bool enable_refit = false;
    bool enable_temporal = false;

    using ipc::LBVH::build;
    void clear() override
    {
        ipc::LBVH::clear();
        reference_edges = reference_faces = nullptr;
        filtering = false;
    }

    void build(ConstPoints points, ConstIndices edges, ConstIndices faces, double radius) override
    {
        filtering = false;
        if (reference_end.rows() == 0 && can_refit(points, edges, faces)) {
            ipc::build_vertex_boxes(points, vertex_boxes, radius);
            refit_boxes(edges, faces);
            return;
        }
        ipc::LBVH::build(points, edges, faces, radius);
        if (enable_refit && points.cols() == 3 && points.rows() > 0) {
            reference_end.resize(0, 0);
            remember_tree(points, edges, faces);
        }
    }

    void build(ConstPoints start, ConstPoints end, ConstIndices edges, ConstIndices faces, double radius) override
    {
        if (reference_end.rows() == end.rows() && can_refit(start, edges, faces)
            && (end - reference_end).rowwise().squaredNorm().maxCoeff() <= motion_limit_sq) {
            ipc::build_vertex_boxes(start, end, vertex_boxes, radius);
            refit_boxes(edges, faces);
        } else {
            ipc::LBVH::build(start, end, edges, faces, radius);
            if (enable_refit && start.cols() == 3 && start.rows() > 0) {
                remember_tree(start, edges, faces);
                reference_end = end;
            }
        }
        // Small Newton steps rarely have enough extra overlap to pay for a temporal pass.
        filtering = enable_temporal && radius == 0 && start.cols() == 3 && start.rows() > 0
            && (start - end).rowwise().squaredNorm().maxCoeff() > 0.0025;
        if (filtering) {
            swept_vertices.resize(start.rows());
            for_each(swept_vertices.size(), [&](size_t i) {
                const Eigen::Array3d a = start.row(i).transpose(), b = end.row(i).transpose();
                swept_vertices[i] = {a, a, b, b};
            });
            prepare(edges, swept_edges, initial_edges);
            prepare(faces, swept_faces, initial_faces);
        }
    }

    // KTF-DESIGN: The caller builds a swept tree once. IPC performs the original
    // traversal, including its triangular EE duplicate suppression. For a pure
    // triangle shell, consume its VF/EE leaf callbacks immediately rather than
    // keeping both per-thread vectors and the merged candidate array alive.
    SweepResult streamed_ccd(const ipc::CollisionMesh& mesh, const Eigen::MatrixXd& start,
                            const Eigen::MatrixXd& end)
    {
        Stream state{mesh, start, end};
        struct Reset {
            Stream*& stream;
            ~Reset() { stream = nullptr; }
        } reset{stream};
        stream = &state;
        ipc::Candidates empty;
        detect_collision_candidates(empty);
        SweepResult result{state.alpha.load(std::memory_order_relaxed)};
        for (const auto& counts : state.counts) {
            result.ee += counts[0];
            result.vf += counts[1];
        }
        return result;
    }

    // KTF-PERF KTF-029: retain only two 32-bit IDs per pair. Keep traversal results
    // separate by thread and consume them in bounded tasks without a merge.
    PackedStats collect_packed()
    {
        struct Reset {
            bool& flag;
            ~Reset() { flag = false; }
        } reset{write_packed};
        write_packed = true;
        ipc::Candidates empty;
        detect_collision_candidates(empty);
        PackedStats stats;
        for (const auto& buckets : packed) {
            stats.ee += buckets[0].pairs.size();
            stats.vf += buckets[1].pairs.size();
            for (const auto& bucket : buckets) {
                stats.bytes += bucket.pairs.capacity() * sizeof(Pair);
                stats.growths += bucket.pairs.capacity() > bucket.last_capacity;
            }
        }
        return stats;
    }

    double packed_ccd(const ipc::CollisionMesh& mesh, const Eigen::MatrixXd& start,
                      const Eigen::MatrixXd& end, double limit = 1.)
    {
        constexpr size_t chunk_size = 256;
        for (size_t kind = 0; kind < 2; ++kind) {
            for (const auto& buckets : packed) {
                const auto& bucket = buckets[kind].pairs;
                for (size_t offset = 0; offset < bucket.size(); offset += chunk_size) {
                    packed_chunks.push_back({bucket.data() + offset,
                        std::min(bucket.size() - offset, chunk_size), kind == 0});
                }
            }
        }
        Stream state{mesh, start, end};
        state.alpha.store(limit, std::memory_order_relaxed);
        tbb::parallel_for(size_t(0), packed_chunks.size(), [&](size_t index) {
            const auto& chunk = packed_chunks[index];
            for (size_t i = 0; i < chunk.size; ++i) {
                const auto& ids = chunk.pairs[i];
                if (chunk.edge_edge) {
                    state.reduce_toi(ipc::EdgeEdgeCandidate(ids[0], ids[1]));
                } else {
                    state.reduce_toi(ipc::FaceVertexCandidate(ids[0], ids[1]));
                }
            }
        });
        return state.alpha.load(std::memory_order_relaxed);
    }

    void release_packed()
    {
        // Warm small queries without retaining the exceptional frame's peak.
        constexpr size_t retained_pairs_per_bucket = 8192;
        packed_chunks.clear();
        if (packed_chunks.capacity() > retained_pairs_per_bucket) {
            std::vector<Chunk>().swap(packed_chunks);
        }
        for (auto& buckets : packed) {
            for (auto& bucket : buckets) {
                if (bucket.pairs.capacity() > retained_pairs_per_bucket) {
                    std::vector<Pair>().swap(bucket.pairs);
                } else {
                    bucket.pairs.clear();
                }
                bucket.last_capacity = bucket.pairs.capacity();
            }
        }
    }

protected:
    bool can_edges_collide(size_t a, size_t b) const override
    {
        if (!ipc::LBVH::can_edges_collide(a, b) || (filtering && definitely_separated(
                swept_edges[a], swept_edges[b], initial_edges[a], initial_edges[b]))) {
            return false;
        }
        if (stream) {
            stream->test(ipc::EdgeEdgeCandidate(a, b), 0);
            return false;
        }
        if (write_packed) {
            packed.local()[0].pairs.push_back({uint32_t(a), uint32_t(b)});
            return false;
        }
        return true;
    }
    bool can_face_vertex_collide(size_t face, size_t vertex) const override
    {
        if (!ipc::LBVH::can_face_vertex_collide(face, vertex) || (filtering && definitely_separated(
                swept_faces[face], swept_vertices[vertex], initial_faces[face], swept_vertices[vertex].min0))) {
            return false;
        }
        if (stream) {
            stream->test(ipc::FaceVertexCandidate(face, vertex), 1);
            return false;
        }
        if (write_packed) {
            packed.local()[1].pairs.push_back({uint32_t(face), uint32_t(vertex)});
            return false;
        }
        return true;
    }
};
} // namespace ktf
