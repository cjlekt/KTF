#include "bridge.h"
#include "profile.hpp"

#include "adaptive_broad.hpp"
#include "reduced_direction.hpp"
#include <ipc/candidates/candidates.hpp>
#include <ipc/ipc.hpp>
#include <ipc/potentials/barrier_potential.hpp>
#include <ipc/potentials/friction_potential.hpp>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_scheduler_observer.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace {
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using Sparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using Triplet = Eigen::Triplet<double>;
using Clock = std::chrono::steady_clock;

constexpr double activation_distance = 0.012;

double elapsed(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

uint64_t pair_key(size_t a, size_t b)
{
    return (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
}

auto vertex(VectorXd& x, int i) { return x.segment<3>(3 * i); }
auto vertex(const VectorXd& x, int i) { return x.segment<3>(3 * i); }

class Activity final : public tbb::task_scheduler_observer {
public:
    explicit Activity(tbb::task_arena& arena) : tbb::task_scheduler_observer(arena) {}
    ~Activity() override { observe(false); }

    void on_scheduler_entry(bool) override
    {
        const auto now = active.fetch_add(1, std::memory_order_relaxed) + 1;
        auto maximum = peak.load(std::memory_order_relaxed);
        while (maximum < now && !peak.compare_exchange_weak(maximum, now, std::memory_order_relaxed)) {}
    }
    void on_scheduler_exit(bool) override { active.fetch_sub(1, std::memory_order_relaxed); }

    std::atomic<uint32_t> active{0}, peak{0};
};

struct Edge {
    int a, b;
    double length;
};

struct Strain {
    int a, b;
    Vector3d axis;
    double excess;
};

struct Cell {
    std::array<int, 3> ids;
    Vector3d rest_normal;
    double thickness, scale, weight;
};

struct Terms {
    double energy = 0;
    VectorXd elastic, momentum;
    MatrixXd local;
    ipc::NormalCollisions normal;
    std::vector<Strain> strain;
};

// Preserve the Python linear operator and Jacobi-preconditioned CG stopping rule.
// SciPy starts from zero and compares the Euclidean residual to rtol * ||b||.
struct LinearScratch {
    VectorXd residual, preconditioned, search, product, inverse;

    void multiply(const Sparse& a, bool parallel)
    {
        if (!parallel || a.rows() < 8192) {
            product.noalias() = a * search;
            return;
        }
        // Each output row retains Eigen's order of accumulation. The task
        // partition never changes a dot product or adds nested OpenMP workers.
        tbb::parallel_for(tbb::blocked_range<Eigen::Index>(0, a.rows(), 2048), [&](const auto& rows) {
            product.segment(rows.begin(), rows.size()).noalias() =
                a.middleRows(rows.begin(), rows.size()) * search;
        });
    }

    void solve(const Sparse& a, const VectorXd& gradient, VectorXd& direction, ktf::Profile& profile)
    {
        // KTF-BUG KTF-033: reduced systems change dimension. Row-sliced
        // multiplication writes into an already sized destination.
        product.resize(a.rows());
        direction.setZero(gradient.size());
        const double tolerance = 0.02 * gradient.norm();
        residual = -gradient;
        profile.time(ktf::preconditioner, [&] { inverse = a.diagonal().cwiseInverse(); });
        double prior = 0;
        for (int i = 0; i < 35 && residual.norm() > tolerance; ++i) {
            if (profile.data) {
                ++profile.data->pcg_iterations;
            }
            preconditioned = inverse.cwiseProduct(residual);
            const double next = residual.dot(preconditioned);
            if (i == 0) {
                search = preconditioned;
            } else {
                search = preconditioned + (next / prior) * search;
            }
            multiply(a, (profile.flags & KTF_IPC_PARALLEL_PCG) != 0);
            const double denominator = search.dot(product);
            if (!std::isfinite(denominator) || denominator <= 0) {
                throw std::runtime_error("IPC linear system lost positive curvature");
            }
            const double alpha = next / denominator;
            direction += alpha * search;
            residual -= alpha * product;
            prior = next;
        }
    }
};
} // namespace

struct ktf_ipc_session {
    uint32_t threads;
    bool tissue;
    bool advanced = false, whole_shell = false;
    double shell_scale = 1., support_jump_sq = 0.;
    int dimension;
    tbb::task_arena arena;
    Activity activity;
    ipc::LBVH broad;
    ktf::AdaptiveBroad static_broad, swept_broad, prefix_broad;
    ipc::CollisionMesh mesh;
    ipc::BarrierPotential barrier{activation_distance, 3500.0};
    ipc::FrictionPotential friction{0.001};

    std::vector<int> used;
    std::vector<Edge> measured;
    std::vector<Cell> cells;
    Sparse material, constant_hessian, correction, hessian;
    VectorXd anchor, inertia, last, previous, support, previous_support,
        prediction, x, trial, delta, gradient, direction;
    MatrixXd last_local, trial_local, prefix_local, motion, anchors;
    Terms current, candidate;
    ipc::NormalCollisions last_contacts, final_contacts;
    ipc::TangentialCollisions tangential;
    LinearScratch linear;
    LinearScratch coarse_linear;
    ktf::ReducedDirection reduced;
    ktf_ipc_g2_metrics g2{};
    std::vector<Triplet> triplets;
    std::vector<double> errors;

    explicit ktf_ipc_session(const ktf_ipc_geometry& input)
        : threads(input.threads), tissue(input.tissue != 0), dimension(static_cast<int>(3 * input.vertices)),
          arena(static_cast<int>(threads)), activity(arena)
    {
        const int n = dimension / 3;
        last = Eigen::Map<const Eigen::VectorXf>(input.rest, dimension).cast<double>();
        previous = last;
        if (!last.allFinite()) {
            throw std::invalid_argument("IPC rest positions must be finite");
        }
        anchor.resize(dimension);
        inertia.resize(dimension);
        std::vector<int> groups(n);
        for (int i = 0; i < n; ++i) {
            double m = input.mobility[i];
            if (!std::isfinite(m) || m <= 0) {
                throw std::invalid_argument("IPC mobility must be positive and finite");
            }
            vertex(anchor, i).setConstant(0.8 / m);
            vertex(inertia, i).setConstant(0.20 / m);
        }

        const auto face_count = input.chest_count + input.limb_count;
        Eigen::MatrixXi faces(face_count, 3);
        std::set<std::pair<int, int>> edges;
        for (size_t i = 0; i < face_count; ++i) {
            const bool chest = i < input.chest_count;
            const uint32_t* ids = chest ? input.chest + 3 * i : input.limb + 3 * (i - input.chest_count);
            for (int j = 0; j < 3; ++j) {
                const int a = checked_vertex(ids[j]);
                const int b = checked_vertex(ids[(j + 1) % 3]);
                if (a == b) {
                    throw std::invalid_argument("IPC face contains a repeated vertex");
                }
                faces(i, j) = a;
                groups[a] = chest ? 1 : 2;
                edges.emplace(std::min(a, b), std::max(a, b));
            }
            if (chest && tissue) {
                std::array<int, 3> face{faces(i, 0), faces(i, 1), faces(i, 2)};
                const Vector3d ab = vertex(last, face[1]) - vertex(last, face[0]);
                const Vector3d ac = vertex(last, face[2]) - vertex(last, face[0]);
                const Vector3d cross = ab.cross(ac);
                const double area = cross.norm();
                if (area > 2e-5) {
                    const double softness = (double(input.mobility[face[0]]) + input.mobility[face[1]]
                        + input.mobility[face[2]]) / 3;
                    const double thickness = 0.10 + 0.27 * softness;
                    const double volume = area * thickness / 6;
                    cells.push_back({face, cross / area, thickness, 6 * volume,
                                     volume * (8 + 12 * (1 - softness))});
                }
            }
        }
        std::vector<int> remap(n, -1);
        for (int i = 0; i < n; ++i) {
            if (groups[i] != 0) {
                remap[i] = static_cast<int>(used.size());
                used.push_back(i);
            }
        }
        for (Eigen::Index i = 0; i < faces.size(); ++i) {
            faces.data()[i] = remap[faces.data()[i]];
        }
        Eigen::MatrixXi edge_indices(edges.size(), 2);
        int row = 0;
        for (const auto& [a, b] : edges) {
            edge_indices.row(row++) << remap[a], remap[b];
        }
        Eigen::VectorXi patch(used.size());
        for (size_t i = 0; i < used.size(); ++i) {
            patch[i] = groups[used[i]];
        }
        gather(last, last_local);
        shell_scale = (last_local.colwise().maxCoeff() - last_local.colwise().minCoeff()).norm();
        mesh = ipc::CollisionMesh(last_local, edge_indices, faces);

        std::unordered_set<uint64_t> excluded;
        excluded.reserve(input.link_count);
        triplets.reserve(12 * input.link_count + dimension);
        for (size_t i = 0; i < input.link_count; ++i) {
            const int a = checked_vertex(input.links[2 * i]);
            const int b = checked_vertex(input.links[2 * i + 1]);
            if (remap[a] >= 0 && remap[b] >= 0) {
                excluded.emplace(pair_key(remap[a], remap[b]));
            }
            const Vector3d axis = vertex(last, b) - vertex(last, a);
            const double length = axis.norm();
            if (length > 0.008) {
                measured.push_back({a, b, length});
            }
            const double k = 2 * (1 + 0.35 * std::abs(axis.y()) / std::max(length, 1e-6));
            for (int d = 0; d < 3; ++d) {
                const int u = 3 * a + d, v = 3 * b + d;
                triplets.emplace_back(u, u, k);
                triplets.emplace_back(v, v, k);
                triplets.emplace_back(u, v, -k);
                triplets.emplace_back(v, u, -k);
            }
        }
        mesh.can_collide = ipc::make_vertex_patches_filter(std::move(patch)) & ipc::CollisionFilter(
            [excluded = std::move(excluded)](size_t a, size_t b) {
                return excluded.count(pair_key(a, b)) == 0;
            });
        material.resize(dimension, dimension);
        material.setFromTriplets(triplets.begin(), triplets.end());
        for (int i = 0; i < dimension; ++i) {
            triplets.emplace_back(i, i, anchor[i] + inertia[i]);
        }
        constant_hessian.resize(dimension, dimension);
        constant_hessian.setFromTriplets(triplets.begin(), triplets.end());
        correction.resize(dimension, dimension);
        hessian.resize(dimension, dimension);
        for (auto* buffer : {&support, &prediction, &x, &trial, &delta, &gradient, &direction,
                             &current.elastic, &current.momentum, &candidate.elastic, &candidate.momentum,
                             &linear.residual, &linear.preconditioned, &linear.search, &linear.product,
                             &linear.inverse}) {
            buffer->resize(dimension);
        }
        for (auto* buffer : {&trial_local, &motion, &current.local, &candidate.local}) {
            buffer->resize(used.size(), 3);
        }
        current.strain.reserve(measured.size());
        candidate.strain.reserve(measured.size());
        errors.reserve(cells.size());
        anchors.resize(cells.size(), 3);
        activity.observe(true);
        run([&] {
            if (ipc::has_intersections(mesh, last_local, &broad)) {
                throw std::invalid_argument("IPC starting patches intersect");
            }
        });
    }

    template<class F>
    void run(F&& f)
    {
        const tbb::global_control limit(tbb::global_control::max_allowed_parallelism, threads);
        arena.execute(std::forward<F>(f));
    }

    int checked_vertex(uint32_t i) const
    {
        if (i >= static_cast<uint32_t>(dimension / 3)) {
            throw std::invalid_argument("IPC topology index is out of bounds");
        }
        return static_cast<int>(i);
    }

    void gather(const VectorXd& xyz, MatrixXd& local) const
    {
        local.resize(used.size(), 3);
        for (size_t i = 0; i < used.size(); ++i) {
            local.row(i) = vertex(xyz, used[i]).transpose();
        }
    }

    void build_contacts(ipc::NormalCollisions& normal, const MatrixXd& vertices, ktf::Profile& profile)
    {
        ipc::Candidates candidates;
        static_broad.enable_refit = (profile.flags & KTF_IPC_REFIT) != 0;
        ipc::LBVH* tree = static_broad.enable_refit ? &static_broad : &broad;
        profile.time(ktf::broad, [&] { candidates.build(mesh, vertices, 0.5 * activation_distance, tree); });
        profile.time(ktf::narrow, [&] { normal.build(candidates, mesh, vertices, activation_distance, 0.); });
    }

    double ccd_step(ktf::Profile& profile, int iteration)
    {
        // KTF-INVARIANT: IPC Toolkit owns the CCD test and accepted step size.
        // The optional broad phase only rejects provably separated swept pairs.
        ipc::Candidates candidates;
        auto* data = profile.data;
        if (data && data->ccd_batches >= std::size(data->batches)) {
            throw std::runtime_error("IPC CCD profiling capacity exceeded");
        }
        auto* batch = data ? &data->batches[data->ccd_batches] : nullptr;
        if (data) {
            batch->rss_before = ktf::peak_rss();
            data->peak_rss_before_broad = std::max(data->peak_rss_before_broad, batch->rss_before);
        }
        auto started = Clock::now();
        swept_broad.enable_temporal = (profile.flags & KTF_IPC_TEMPORAL) != 0;
        swept_broad.enable_refit = (profile.flags & KTF_IPC_SWEPT_REFIT) != 0;
        const bool triangle_shell = mesh.dim() == 3 && mesh.num_codim_vertices() == 0 && mesh.planes.empty();
        const bool packing = (profile.flags & KTF_IPC_PACKED_CCD) && triangle_shell;
        const bool streaming = !packing && (profile.flags & KTF_IPC_STREAM_CCD) && triangle_shell;
        ipc::LBVH* tree = (packing || streaming || swept_broad.enable_temporal || swept_broad.enable_refit)
            ? &swept_broad : &broad;
        struct Release {
            ktf::AdaptiveBroad* tree;
            ~Release() { if (tree) tree->release_packed(); }
        } release{packing ? &swept_broad : nullptr};
        const bool adaptive = (profile.flags & KTF_IPC_ADAPTIVE_PREFIX) != 0;
        double horizon = 0.8;
        bool scout = false;
        if (packing && (profile.flags & KTF_IPC_PREFIX_CCD)
            && (!adaptive || (iteration == 0 && support_jump_sq > 0.0081 * shell_scale * shell_scale))) {
            const double sweep_sq = (trial_local - current.local).rowwise().squaredNorm().maxCoeff();
            scout = sweep_sq > 0.09;
            if (adaptive) {
                // KTF-PERF KTF-035: investigate only a large command jump at
                // the first Newton direction. Normal iterations skip the scout.
                const double relative = std::sqrt(sweep_sq) / std::max(1e-8, shell_scale);
                horizon = std::clamp(0.76 + 0.16 * relative, 0.76, 0.86);
            }
        }
        if (scout) {
            ++g2.prefix_attempts;
            // KTF-INVARIANT KTF-031: prefix boxes cover the original linear
            // trajectory up to the trial horizon, with padding beyond Toolkit
            // 1.6.1's effective CCD distance cap (1e-4 at dmin=0).
            // Use original end positions in CCD and accept only a witnessed
            // earlier impact. An empty/clear prefix cannot shorten a step.
            constexpr double padding = 1e-4 + 2 * ipc::TightInclusionCCD::DEFAULT_TOLERANCE;
            Release release_prefix{&prefix_broad};
            const auto tested = profile.time(ktf::broad, [&] {
                prefix_local = current.local + horizon * (trial_local - current.local);
                prefix_broad.can_vertices_collide = mesh.can_collide;
                prefix_broad.build(current.local, prefix_local, mesh.edges(), mesh.faces(), padding);
                return prefix_broad.collect_packed();
            });
            const double prefix_broad_ms = elapsed(started);
            profile.check();
            started = Clock::now();
            const double toi = profile.time(ktf::ccd, [&] {
                return prefix_broad.packed_ccd(mesh, current.local, trial_local, horizon);
            });
            if (toi < horizon && (profile.flags & KTF_IPC_VERIFY_PREFIX)) {
                ipc::Candidates reference;
                reference.build(mesh, current.local, trial_local, 0., &broad);
                const double full = reference.compute_collision_free_stepsize(
                    mesh, current.local, trial_local, 0.);
                if (std::abs(full - toi) > 2e-6) {
                    throw std::runtime_error("Prefix CCD differs from full sweep on the same input");
                }
            }
            if (data) {
                data->ccd_stencils += tested.ee + tested.vf;
                data->peak_ccd_candidates = std::max(data->peak_ccd_candidates, tested.ee + tested.vf);
                data->peak_candidate_bytes = std::max(data->peak_candidate_bytes, tested.bytes);
                data->ccd_output_allocations += tested.growths;
                const auto rss = ktf::peak_rss();
                data->peak_rss_after_broad = std::max(data->peak_rss_after_broad, rss);
                data->peak_rss_after_ccd = std::max(data->peak_rss_after_ccd, rss);
                if (toi < horizon) {
                    ++data->ccd_batches;
                    batch->edge_edge = tested.ee;
                    batch->face_vertex = tested.vf;
                    batch->candidates = tested.ee + tested.vf;
                    batch->candidate_bytes = tested.bytes;
                    batch->broad_ms = prefix_broad_ms;
                    batch->narrow_ms = elapsed(started);
                    batch->alpha = toi;
                    batch->rss_after_broad = batch->rss_after_narrow = rss;
                }
            }
            if (toi < horizon) {
                ++g2.prefix_accepted;
                return toi;
            }
            started = Clock::now();
        }
        ktf::AdaptiveBroad::PackedStats packed;
        profile.time(ktf::broad, [&] {
            if (packing || streaming) {
                tree->can_vertices_collide = mesh.can_collide;
                tree->build(current.local, trial_local, mesh.edges(), mesh.faces(), 0.);
                if (packing) {
                    packed = swept_broad.collect_packed();
                }
            } else {
                candidates.build(mesh, current.local, trial_local, 0., tree);
            }
        });
        if (data) {
            batch->broad_ms = elapsed(started);
            const auto bytes = [](const auto& entries) { return entries.capacity() * sizeof(entries[0]); };
            const uint64_t capacity = packed.bytes + bytes(candidates.vv_candidates) + bytes(candidates.ev_candidates)
                + bytes(candidates.ee_candidates) + bytes(candidates.fv_candidates) + bytes(candidates.pv_candidates);
            ++data->ccd_batches;
            // The Toolkit dispatches one stencil per candidate. Internal Tight Inclusion
            // subdivisions and allocator activity are not reported by its public API.
            const uint64_t total = candidates.size() + packed.ee + packed.vf;
            data->ccd_stencils += total;
            data->peak_ccd_candidates = std::max(data->peak_ccd_candidates, total);
            data->peak_candidate_bytes = std::max(data->peak_candidate_bytes, capacity);
            data->ccd_output_allocations += packed.growths + !candidates.vv_candidates.empty() + !candidates.ev_candidates.empty()
                + !candidates.ee_candidates.empty() + !candidates.fv_candidates.empty() + !candidates.pv_candidates.empty();
            batch->candidates = total;
            batch->edge_edge = candidates.ee_candidates.size() + packed.ee;
            batch->face_vertex = candidates.fv_candidates.size() + packed.vf;
            batch->candidate_bytes = capacity;
            batch->rss_after_broad = ktf::peak_rss();
            data->peak_rss_after_broad = std::max(data->peak_rss_after_broad, batch->rss_after_broad);
        }
        profile.check();
        started = Clock::now();
        ktf::AdaptiveBroad::SweepResult streamed{};
        const double alpha = profile.time(ktf::ccd, [&] {
            if (packing) {
                return swept_broad.packed_ccd(mesh, current.local, trial_local);
            }
            if (streaming) {
                streamed = swept_broad.streamed_ccd(mesh, current.local, trial_local);
                return streamed.alpha;
            }
            return candidates.compute_collision_free_stepsize(mesh, current.local, trial_local, 0.);
        });
        if (data) {
            if (streaming) {
                batch->edge_edge = streamed.ee;
                batch->face_vertex = streamed.vf;
                batch->candidates = streamed.ee + streamed.vf;
                data->ccd_stencils += batch->candidates;
                data->peak_ccd_candidates = std::max(data->peak_ccd_candidates, batch->candidates);
            }
            batch->narrow_ms = elapsed(started);
            batch->alpha = alpha;
            batch->rss_after_narrow = ktf::peak_rss();
            data->peak_rss_after_ccd = std::max(data->peak_rss_after_ccd, batch->rss_after_narrow);
        }
        return alpha;
    }

    void build_terms(const VectorXd& points, Terms& terms, ktf::Profile& profile)
    {
        profile.time(ktf::energy, [&] {
            delta = points - support;
            terms.elastic.noalias() = material * delta;
            terms.elastic += anchor.cwiseProduct(delta);
            terms.momentum = points - prediction;
            terms.energy = 0.5 * (delta.dot(terms.elastic) + inertia.dot(terms.momentum.cwiseAbs2()));
            terms.strain.clear();
            for (const auto& edge : measured) {
                const Vector3d axis = vertex(points, edge.b) - vertex(points, edge.a);
                const double length = axis.norm();
                double excess = std::max(length - (tissue ? 1.65 : 2.5) * edge.length, 0.0);
                if (tissue) {
                    excess += std::min(length - 0.70 * edge.length, 0.0);
                }
                if (excess != 0 && length > 1e-9) {
                    terms.strain.push_back({edge.a, edge.b, axis / length, excess});
                    terms.energy += 60 * excess * excess;
                }
            }
            gather(points, terms.local);
        });
        build_contacts(terms.normal, terms.local, profile);
        profile.time(ktf::energy, [&] { terms.energy += barrier(terms.normal, mesh, terms.local); });
    }

    void prepare_anchors()
    {
        for (size_t i = 0; i < cells.size(); ++i) {
            const auto& c = cells[i];
            const Vector3d a = vertex(support, c.ids[0]), b = vertex(support, c.ids[1]),
                           d = vertex(support, c.ids[2]);
            Vector3d normal = (b - a).cross(d - a);
            const double length = normal.norm();
            normal = length > 1e-9 ? (normal / length).eval() : c.rest_normal;
            anchors.row(i) = ((a + b + d) / 3 - normal * c.thickness).transpose();
        }
    }

    double volume_terms(const VectorXd& points, bool derivatives, ktf_ipc_volume_stats* stats = nullptr)
    {
        double energy = 0;
        double min_ratio = std::numeric_limits<double>::infinity();
        uint64_t inverted = 0;
        if (stats) {
            errors.clear();
        }
        for (size_t i = 0; i < cells.size(); ++i) {
            const auto& cell = cells[i];
            const Vector3d center = anchors.row(i).transpose();
            const Vector3d a = vertex(points, cell.ids[0]) - center;
            const Vector3d b = vertex(points, cell.ids[1]) - center;
            const Vector3d c = vertex(points, cell.ids[2]) - center;
            const Vector3d bc = b.cross(c);
            const double error = a.dot(bc) / cell.scale - 1;
            const double collapse = std::min(error + 0.35, 0.);
            energy += 0.5 * cell.weight * (error * error + 8 * collapse * collapse);
            if (stats) {
                errors.push_back(std::abs(error));
                min_ratio = std::min(min_ratio, 1 + error);
                inverted += error <= -1;
            }
            if (derivatives) {
                Eigen::Matrix<double, 9, 1> jacobian;
                jacobian << bc, c.cross(a), a.cross(b);
                jacobian /= cell.scale;
                std::array<int, 9> dofs;
                for (int corner = 0; corner < 3; ++corner) {
                    vertex(gradient, cell.ids[corner]) +=
                        cell.weight * (error + 8 * collapse) * jacobian.segment<3>(3 * corner);
                    for (int d = 0; d < 3; ++d) {
                        dofs[3 * corner + d] = 3 * cell.ids[corner] + d;
                    }
                }
                append_outer(dofs, jacobian, cell.weight * (collapse < 0 ? 9 : 1));
            }
        }
        if (stats && !errors.empty()) {
            std::sort(errors.begin(), errors.end());
            const auto quantile = [&](double fraction) {
                const double offset = fraction * (errors.size() - 1);
                const auto i = static_cast<size_t>(offset);
                return errors[i] + (offset - i) * (errors[std::min(i + 1, errors.size() - 1)] - errors[i]);
            };
            *stats = {quantile(0.5), quantile(0.95), min_ratio, inverted, 1};
        }
        return energy;
    }

    template<size_t N, class Derivative>
    void append_outer(const std::array<int, N>& dofs, const Derivative& derivative, double weight)
    {
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < N; ++j) {
                const double entry = weight * derivative[i] * derivative[j];
                if (entry != 0) {
                    triplets.emplace_back(dofs[i], dofs[j], entry);
                }
            }
        }
    }

    int full_dof(int local) const { return 3 * used[local / 3] + local % 3; }

    void add_contact_gradient(const VectorXd& g)
    {
        for (Eigen::Index i = 0; i < g.size(); ++i) {
            gradient[full_dof(static_cast<int>(i))] += g[i];
        }
    }

    void assemble(double& energy, ktf::Profile& profile)
    {
        triplets.clear();
        profile.time(ktf::gradient, [&] {
            gradient = current.elastic + inertia.cwiseProduct(current.momentum);
            for (const auto& strain : current.strain) {
                const Vector3d force = 120 * strain.excess * strain.axis;
                vertex(gradient, strain.a) -= force;
                vertex(gradient, strain.b) += force;
                Eigen::Matrix<double, 6, 1> axis;
                axis << -strain.axis, strain.axis;
                const int a = 3 * strain.a, b = 3 * strain.b;
                append_outer(std::array<int, 6>{a, a + 1, a + 2, b, b + 1, b + 2}, axis, 120);
            }
            energy += volume_terms(x, true);
            add_contact_gradient(barrier.gradient(current.normal, mesh, current.local));
            motion = current.local - last_local;
            if (tissue) {
                energy += profile.time(ktf::energy, [&] { return friction(tangential, mesh, motion); });
                add_contact_gradient(friction.gradient(tangential, mesh, motion));
            }
        });
    }

    void merge_hessian()
    {
        // KTF-PERF KTF-030: evaluate the same compressed row-wise sum in retained
        // storage. No cached contact pattern, including when the active set changes.
        hessian.setZero();
        hessian.reserve(constant_hessian.nonZeros() + correction.nonZeros());
        for (int row = 0; row < hessian.outerSize(); ++row) {
            hessian.startVec(row);
            Sparse::InnerIterator a(constant_hessian, row), b(correction, row);
            while (a || b) {
                if (!b || (a && a.index() < b.index())) {
                    hessian.insertBack(row, a.index()) = a.value();
                    ++a;
                } else if (!a || b.index() < a.index()) {
                    hessian.insertBack(row, b.index()) = b.value();
                    ++b;
                } else {
                    hessian.insertBack(row, a.index()) = a.value() + b.value();
                    ++a;
                    ++b;
                }
            }
        }
        hessian.finalize();
    }

    void build_hessian(ktf::Profile& profile)
    {
        auto ipc_hessian = profile.time(ktf::hessian, [&] {
            auto matrix = barrier.hessian(current.normal, mesh, current.local, ipc::PSDProjectionMethod::CLAMP);
            if (tissue) {
                matrix += friction.hessian(tangential, mesh, motion, ipc::PSDProjectionMethod::CLAMP);
            }
            return matrix;
        });
        profile.time(ktf::assembly, [&] {
            for (int j = 0; j < ipc_hessian.outerSize(); ++j) {
                for (Eigen::SparseMatrix<double>::InnerIterator it(ipc_hessian, j); it; ++it) {
                    triplets.emplace_back(full_dof(static_cast<int>(it.row())),
                                          full_dof(static_cast<int>(it.col())), it.value());
                }
            }
            correction.setFromTriplets(triplets.begin(), triplets.end());
            const auto allocated = hessian.data().allocatedSize();
            if (profile.flags & KTF_IPC_BASELINE_SPARSE) {
                hessian = constant_hessian + correction;
            } else {
                merge_hessian();
            }
            if (profile.data) {
                profile.data->hessian_growths += allocated < hessian.data().allocatedSize();
                profile.data->hessian_peak_nnz = std::max<uint64_t>(profile.data->hessian_peak_nnz, hessian.nonZeros());
            }
        });
    }

    void advance(const float* input, float* output, ktf_ipc_stats& stats, ktf::Profile& profile)
    {
        advanced = true;
        g2 = {};
        g2.full_dofs = g2.min_reduced_dofs = dimension;
        if (profile.flags & KTF_IPC_REDUCED_DIRECTION) {
            reduced.begin_step();
        }
        const auto started = Clock::now();
        auto clock = started;
        const auto triplet_capacity = triplets.capacity();
        const auto correction_capacity = correction.data().allocatedSize();
        const auto hessian_capacity = hessian.data().allocatedSize();
        profile.switch_to(ktf::boundary);
        profile.check();
        support = Eigen::Map<const Eigen::VectorXf>(input, dimension).cast<double>();
        if (!support.allFinite()) {
            throw std::invalid_argument("Invalid IPC support");
        }
        if (profile.flags & KTF_IPC_ADAPTIVE_PREFIX) {
            const VectorXd& base = previous_support.size() ? previous_support : last;
            support_jump_sq = (support - base).reshaped(3, dimension / 3).colwise().squaredNorm().maxCoeff();
        }
        stats.boundary_ms += elapsed(clock);
        profile.switch_to(ktf::other);

        prediction = last + 0.5 * (last - previous);
        x = last;
        gather(last, last_local);
        prepare_anchors();
        if (tissue) {
            build_contacts(last_contacts, last_local, profile);
            profile.time(ktf::narrow, [&] { tangential.build(mesh, last_local, last_contacts, barrier, 0.08); });
            stats.friction = tangential.size();
        }
        bool accepted_terms = false;
        for (int iteration = 0; iteration < 16; ++iteration) {
            profile.check();
            if (profile.data) {
                ++profile.data->iterations;
            }
            if (!accepted_terms) {
                clock = Clock::now();
                build_terms(x, current, profile);
                stats.contact_ms += elapsed(clock);
            }
            clock = Clock::now();
            double energy = current.energy;
            assemble(energy, profile);
            stats.residual = gradient.cwiseAbs().maxCoeff();
            if (stats.residual < 1e-5) {
                break;
            }
            build_hessian(profile);
            profile.check();
            stats.derivative_ms += elapsed(clock);
            clock = Clock::now();
            const double slope = profile.time(ktf::linear, [&] {
                bool coarse = false;
                if (profile.flags & KTF_IPC_REDUCED_DIRECTION) {
                    auto contacts = [&](const auto& mark) {
                        for (const auto* list : {&current.normal, &last_contacts}) {
                            for (size_t i = 0; i < list->size(); ++i) {
                                for (const auto id : (*list)[i].vertex_ids(mesh.edges(), mesh.faces())) {
                                    if (id >= 0) {
                                        mark(used[id]);
                                    }
                                }
                            }
                        }
                    };
                    coarse = reduced.direction(hessian, material, gradient, x, support, last,
                        previous, direction, g2, contacts,
                        [&](const Sparse& a, const VectorXd& b, VectorXd& d) {
                            coarse_linear.solve(a, b, d, profile);
                        });
                }
                if (!coarse) {
                    linear.solve(hessian, gradient, direction, profile);
                }
                return gradient.dot(direction);
            });
            stats.linear_ms += elapsed(clock);
            if (!std::isfinite(slope) || slope >= 0) {
                break;
            }
            clock = Clock::now();
            trial = x + direction;
            gather(trial, trial_local);
            double alpha = ccd_step(profile, iteration);
            stats.ccd_ms += elapsed(clock);
            clock = Clock::now();
            bool accepted = false;
            profile.time(ktf::search, [&] {
                for (int attempt = 0; attempt < 12 && alpha >= 1e-10; ++attempt) {
                    profile.check();
                    trial = x + alpha * direction;
                    build_terms(trial, candidate, profile);
                    double next = profile.time(ktf::energy, [&] { return candidate.energy + volume_terms(trial, false); });
                    if (tissue) {
                        motion = candidate.local - last_local;
                        next += profile.time(ktf::energy, [&] { return friction(tangential, mesh, motion); });
                    }
                    ++stats.trials;
                    if (next <= energy + 1e-4 * alpha * slope) {
                        x.swap(trial);
                        if (tissue) {
                            std::swap(current, candidate);
                        }
                        accepted_terms = tissue;
                        accepted = true;
                        ++stats.steps;
                        break;
                    }
                    alpha *= 0.5;
                }
            });
            stats.search_ms += elapsed(clock);
            if (!accepted) {
                break;
            }
        }
        profile.check();
        profile.time(ktf::validation, [&] {
            // Validate exactly the precision consumed by the viewer before changing history.
            for (auto& coordinate : x) {
                coordinate = static_cast<float>(coordinate);
            }
            gather(x, trial_local);
            if (!x.allFinite() || ipc::has_intersections(mesh, trial_local, &broad)) {
                throw std::runtime_error("IPC result rejected; checkpoint retained");
            }
            final_contacts.build(mesh, trial_local, activation_distance, 0., &broad);
            stats.contacts = final_contacts.size();
            stats.vv = final_contacts.vv_collisions.size();
            stats.ev = final_contacts.ev_collisions.size();
            stats.fv = final_contacts.fv_collisions.size();
            stats.ee = final_contacts.ee_collisions.size();
            stats.gap = stats.contacts ? std::sqrt(final_contacts.compute_minimum_distance(mesh, trial_local))
                                       : std::numeric_limits<double>::quiet_NaN();
            stats.rms = std::sqrt((x - support).squaredNorm() / (dimension / 3));
            volume_terms(support, false, &stats.volume_input);
            volume_terms(x, false, &stats.volume_output);
        });
        profile.check();
        profile.switch_to(ktf::boundary);
        clock = Clock::now();
        Eigen::Map<Eigen::VectorXf>(output, dimension) = x.cast<float>();
        previous.swap(last);
        last.swap(x);
        if (profile.flags & KTF_IPC_ADAPTIVE_PREFIX) {
            previous_support = support;
        }
        stats.boundary_ms += elapsed(clock);
        stats.boundary_copy_bytes = 2 * static_cast<uint64_t>(dimension) * sizeof(float);
        stats.tracked_buffer_growths = (triplet_capacity < triplets.capacity())
            + (correction_capacity < correction.data().allocatedSize())
            + (hessian_capacity < hessian.data().allocatedSize());
        stats.threads = threads;
        stats.peak_tasks = activity.peak.load(std::memory_order_relaxed);
        stats.math_ms = elapsed(started) - stats.boundary_ms;
    }
};

namespace {
template<class F>
int32_t guarded(char* error, size_t size, F&& f) noexcept
{
    try {
        f();
        return 0;
    } catch (const ktf::Cancelled& e) {
        if (error && size) {
            std::snprintf(error, size, "%s", e.what());
        }
        return 2;
    } catch (const std::exception& e) {
        if (error && size) {
            std::snprintf(error, size, "%s", e.what());
        }
    } catch (...) {
        if (error && size) {
            std::snprintf(error, size, "Unknown exception in IPC");
        }
    }
    return 1;
}
} // namespace

uint32_t ktf_ipc_version(void) { return KTF_IPC_ABI_VERSION; }
uint32_t ktf_ipc_stage_g(void)
{
    return KTF_IPC_REFIT | KTF_IPC_TEMPORAL | KTF_IPC_STREAM_CCD | KTF_IPC_PACKED_CCD
        | KTF_IPC_SWEPT_REFIT | KTF_IPC_PREFIX_CCD | KTF_IPC_REDUCED_DIRECTION | KTF_IPC_VERIFY_PREFIX
        | KTF_IPC_ADAPTIVE_PREFIX;
}

int32_t ktf_ipc_get_g2_metrics(const ktf_ipc_session* session, ktf_ipc_g2_metrics* result)
{
    if (!session || !result) {
        return 1;
    }
    *result = session->g2;
    return 0;
}

int32_t ktf_ipc_create(const ktf_ipc_geometry* geometry, ktf_ipc_session** out, char* error, size_t size)
{
    return guarded(error, size, [&] {
        if (!out) {
            throw std::invalid_argument("Missing IPC session output");
        }
        *out = nullptr;
        if (!geometry || !geometry->rest || !geometry->mobility || !geometry->links
            || !geometry->chest || !geometry->limb || !geometry->vertices
            || !geometry->chest_count || !geometry->limb_count || !geometry->threads
            || geometry->threads > 1024 || geometry->vertices > size_t(INT32_MAX / 3)
            || geometry->chest_count > size_t(INT32_MAX / 3)
            || geometry->limb_count > size_t(INT32_MAX / 3)
            || geometry->link_count > size_t(INT32_MAX / 12)) {
            throw std::invalid_argument("Invalid IPC geometry");
        }
        *out = new ktf_ipc_session(*geometry);
    });
}

void ktf_ipc_destroy(ktf_ipc_session* session) { delete session; }

int32_t ktf_ipc_use_whole_shell(ktf_ipc_session* session, const uint32_t* triangles,
                              size_t count, char* error, size_t size)
{
    return guarded(error, size, [&] {
        if (!session || !triangles || !count || count > size_t(INT32_MAX / 3)
            || session->advanced || session->whole_shell) {
            throw std::invalid_argument("Invalid whole-shell configuration");
        }
        Eigen::MatrixXi faces(count, 3);
        std::set<std::pair<int, int>> topology_edges;
        for (size_t face = 0; face < count; ++face) {
            const auto* ids = triangles + 3 * face;
            for (int k = 0; k < 3; ++k) {
                const int a = session->checked_vertex(ids[k]);
                const int b = session->checked_vertex(ids[(k + 1) % 3]);
                if (a == b) {
                    throw std::invalid_argument("Whole shell contains a repeated triangle vertex");
                }
                faces(face, k) = a;
                topology_edges.emplace(std::min(a, b), std::max(a, b));
            }
        }
        Eigen::MatrixXi edges(topology_edges.size(), 2);
        int row = 0;
        for (const auto& [a, b] : topology_edges) {
            edges.row(row++) << a, b;
        }
        const MatrixXd rest = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>(
            session->last.data(), session->dimension / 3, 3);
        auto candidate = ipc::CollisionMesh(rest, edges, faces);
        session->run([&] {
            // KTF-INVARIANT KTF-034: contact barriers require an admissible
            // beginning. Import diagnostics and untangling are separate.
            ipc::LBVH validation;
            if (ipc::has_intersections(candidate, rest, &validation)) {
                throw std::invalid_argument("Whole shell starts with self-intersections; run import diagnostics");
            }
        });
        session->mesh = std::move(candidate);
        session->used.resize(rest.rows());
        std::iota(session->used.begin(), session->used.end(), 0);
        session->whole_shell = true;
    });
}

int32_t ktf_ipc_advance(ktf_ipc_session* session, const float* input, float* output, size_t vertices,
                       ktf_ipc_stats* stats, char* error, size_t size)
{
    return ktf_ipc_advance_profiled(session, input, output, vertices, stats, nullptr, 0, nullptr, nullptr, error, size);
}

int32_t ktf_ipc_advance_profiled(ktf_ipc_session* session, const float* input, float* output,
                                size_t vertices, ktf_ipc_stats* stats, ktf_ipc_profile* output_profile,
                                uint32_t flags, ktf_ipc_cancel cancel, void* context, char* error, size_t size)
{
    return guarded(error, size, [&] {
        if (!session || !input || !output || !stats || vertices != size_t(session->dimension / 3)) {
            throw std::invalid_argument("Invalid IPC pose buffers");
        }
        *stats = {};
        if (output_profile) {
            *output_profile = {};
        }
        const auto requested = Clock::now();
        session->activity.peak.store(session->activity.active.load(std::memory_order_relaxed),
                                     std::memory_order_relaxed);
        session->run([&] {
            stats->wait_ms = elapsed(requested);
            const double cpu = output_profile ? ktf::process_cpu_ms() : 0;
            ktf::Profile profile{output_profile, flags, cancel, context};
            session->advance(input, output, *stats, profile);
            if (output_profile) {
                output_profile->process_cpu_ms = std::max(0., ktf::process_cpu_ms() - cpu);
            }
        });
    });
}

int32_t ktf_ipc_probe(ktf_ipc_session* s, const float* from, const float* to, const double* direction,
                     size_t vertices, double* scalars, double* vectors, char* error, size_t size)
{
    return guarded(error, size, [&] {
        if (!s || !from || !to || !direction || !scalars || !vectors || vertices != size_t(s->dimension / 3)) {
            throw std::invalid_argument("Invalid IPC probe buffers");
        }
        const VectorXd start = Eigen::Map<const Eigen::VectorXf>(from, s->dimension).cast<double>();
        const VectorXd end = Eigen::Map<const Eigen::VectorXf>(to, s->dimension).cast<double>();
        const Eigen::Map<const VectorXd> drive(direction, s->dimension);
        if (!start.allFinite() || !end.allFinite() || !drive.allFinite()) {
            throw std::invalid_argument("IPC probe inputs must be finite");
        }
        s->run([&] {
            MatrixXd a, b;
            s->gather(start, a);
            s->gather(end, b);
            const MatrixXd motion = b - a;
            ipc::NormalCollisions normal;
            normal.build(s->mesh, a, activation_distance, 0., &s->broad);
            ipc::TangentialCollisions tangent;
            tangent.build(s->mesh, a, normal, s->barrier, 0.08);
            VectorXd local_drive(3 * s->used.size());
            for (Eigen::Index i = 0; i < local_drive.size(); ++i) {
                local_drive[i] = drive[s->full_dof(static_cast<int>(i))];
            }
            const auto projection = ipc::PSDProjectionMethod::CLAMP;
            const std::array<VectorXd, 4> results{
                s->barrier.gradient(normal, s->mesh, a),
                s->friction.gradient(tangent, s->mesh, motion),
                s->barrier.hessian(normal, s->mesh, a, projection) * local_drive,
                s->friction.hessian(tangent, s->mesh, motion, projection) * local_drive,
            };
            std::fill_n(vectors, size_t(4) * s->dimension, 0.);
            for (size_t row = 0; row < results.size(); ++row) {
                for (Eigen::Index i = 0; i < local_drive.size(); ++i) {
                    vectors[row * s->dimension + s->full_dof(static_cast<int>(i))] = results[row][i];
                }
            }
            scalars[0] = s->barrier(normal, s->mesh, a);
            scalars[1] = s->friction(tangent, s->mesh, motion);
            scalars[2] = ipc::compute_collision_free_stepsize(s->mesh, a, b, 0., &s->broad);
            scalars[3] = static_cast<double>(normal.size());
        });
    });
}
