#include "bridge.h"

#include <ipc/broad_phase/lbvh.hpp>
#include <ipc/ipc.hpp>
#include <ipc/potentials/barrier_potential.hpp>
#include <ipc/potentials/friction_potential.hpp>
#include <oneapi/tbb/global_control.h>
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

    void solve(const Sparse& a, const VectorXd& gradient, VectorXd& direction)
    {
        direction.setZero(gradient.size());
        const double tolerance = 0.02 * gradient.norm();
        residual = -gradient;
        inverse = a.diagonal().cwiseInverse();
        double prior = 0;
        for (int i = 0; i < 35 && residual.norm() > tolerance; ++i) {
            preconditioned = inverse.cwiseProduct(residual);
            const double next = residual.dot(preconditioned);
            if (i == 0) {
                search = preconditioned;
            } else {
                search = preconditioned + (next / prior) * search;
            }
            product.noalias() = a * search;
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
    int dimension;
    tbb::task_arena arena;
    Activity activity;
    ipc::LBVH broad;
    ipc::CollisionMesh mesh;
    ipc::BarrierPotential barrier{activation_distance, 3500.0};
    ipc::FrictionPotential friction{0.001};

    std::vector<int> used;
    std::vector<Edge> measured;
    std::vector<Cell> cells;
    Sparse material, constant_hessian, correction, hessian;
    VectorXd anchor, inertia, last, previous, support, prediction, x, trial, delta, gradient, direction;
    MatrixXd last_local, trial_local, motion, anchors;
    Terms current, candidate;
    ipc::NormalCollisions last_contacts, final_contacts;
    ipc::TangentialCollisions tangential;
    LinearScratch linear;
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

    void build_terms(const VectorXd& points, Terms& terms)
    {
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
        terms.normal.build(mesh, terms.local, activation_distance, 0., &broad);
        terms.energy += barrier(terms.normal, mesh, terms.local);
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

    void assemble(double& energy)
    {
        triplets.clear();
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
            energy += friction(tangential, mesh, motion);
            add_contact_gradient(friction.gradient(tangential, mesh, motion));
        }
    }

    void build_hessian()
    {
        auto ipc_hessian = barrier.hessian(current.normal, mesh, current.local, ipc::PSDProjectionMethod::CLAMP);
        if (tissue) {
            ipc_hessian += friction.hessian(tangential, mesh, motion, ipc::PSDProjectionMethod::CLAMP);
        }
        for (int j = 0; j < ipc_hessian.outerSize(); ++j) {
            for (Eigen::SparseMatrix<double>::InnerIterator it(ipc_hessian, j); it; ++it) {
                triplets.emplace_back(full_dof(static_cast<int>(it.row())),
                                      full_dof(static_cast<int>(it.col())), it.value());
            }
        }
        correction.setFromTriplets(triplets.begin(), triplets.end());
        hessian = constant_hessian + correction;
    }

    void advance(const float* input, float* output, ktf_ipc_stats& stats)
    {
        const auto started = Clock::now();
        auto clock = started;
        const auto triplet_capacity = triplets.capacity();
        const auto correction_capacity = correction.data().allocatedSize();
        const auto hessian_capacity = hessian.data().allocatedSize();
        support = Eigen::Map<const Eigen::VectorXf>(input, dimension).cast<double>();
        if (!support.allFinite()) {
            throw std::invalid_argument("Invalid IPC support");
        }
        stats.boundary_ms += elapsed(clock);

        prediction = last + 0.5 * (last - previous);
        x = last;
        gather(last, last_local);
        prepare_anchors();
        if (tissue) {
            last_contacts.build(mesh, last_local, activation_distance, 0., &broad);
            tangential.build(mesh, last_local, last_contacts, barrier, 0.08);
            stats.friction = tangential.size();
        }
        bool accepted_terms = false;
        for (int iteration = 0; iteration < 16; ++iteration) {
            if (!accepted_terms) {
                clock = Clock::now();
                build_terms(x, current);
                stats.contact_ms += elapsed(clock);
            }
            clock = Clock::now();
            double energy = current.energy;
            assemble(energy);
            stats.residual = gradient.cwiseAbs().maxCoeff();
            if (stats.residual < 1e-5) {
                break;
            }
            build_hessian();
            stats.derivative_ms += elapsed(clock);
            clock = Clock::now();
            linear.solve(hessian, gradient, direction);
            const double slope = gradient.dot(direction);
            stats.linear_ms += elapsed(clock);
            if (!std::isfinite(slope) || slope >= 0) {
                break;
            }
            clock = Clock::now();
            trial = x + direction;
            gather(trial, trial_local);
            double alpha = ipc::compute_collision_free_stepsize(mesh, current.local, trial_local, 0., &broad);
            stats.ccd_ms += elapsed(clock);
            clock = Clock::now();
            bool accepted = false;
            for (int attempt = 0; attempt < 12 && alpha >= 1e-10; ++attempt) {
                trial = x + alpha * direction;
                build_terms(trial, candidate);
                double next = candidate.energy + volume_terms(trial, false);
                if (tissue) {
                    motion = candidate.local - last_local;
                    next += friction(tangential, mesh, motion);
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
            stats.search_ms += elapsed(clock);
            if (!accepted) {
                break;
            }
        }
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
        clock = Clock::now();
        Eigen::Map<Eigen::VectorXf>(output, dimension) = x.cast<float>();
        previous.swap(last);
        last.swap(x);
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

int32_t ktf_ipc_advance(ktf_ipc_session* session, const float* input, float* output, size_t vertices,
                       ktf_ipc_stats* stats, char* error, size_t size)
{
    return guarded(error, size, [&] {
        if (!session || !input || !output || !stats || vertices != size_t(session->dimension / 3)) {
            throw std::invalid_argument("Invalid IPC pose buffers");
        }
        *stats = {};
        const auto requested = Clock::now();
        session->activity.peak.store(session->activity.active.load(std::memory_order_relaxed),
                                     std::memory_order_relaxed);
        session->run([&] {
            stats->wait_ms = elapsed(requested);
            session->advance(input, output, *stats);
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
