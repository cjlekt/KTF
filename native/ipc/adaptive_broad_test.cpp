#include "adaptive_broad.hpp"
#include "reduced_direction.hpp"
#include <ipc/candidates/candidates.hpp>
#include <ipc/collision_mesh.hpp>
#include <Eigen/Cholesky>
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
using Pair = std::pair<ipc::index_t, ipc::index_t>;

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::set<Pair> edge_keys(const ipc::Candidates& candidates)
{
    std::set<Pair> keys;
    for (const auto& pair : candidates.ee_candidates) {
        keys.emplace(std::minmax(pair.edge0_id, pair.edge1_id));
    }
    require(keys.size() == candidates.ee_candidates.size(), "Duplicate EE candidates");
    return keys;
}

std::set<Pair> face_keys(const ipc::Candidates& candidates)
{
    std::set<Pair> keys;
    for (const auto& pair : candidates.fv_candidates) {
        keys.emplace(pair.face_id, pair.vertex_id);
    }
    require(keys.size() == candidates.fv_candidates.size(), "Duplicate VF candidates");
    return keys;
}

template<class Candidates, class Key>
void check_removed(const Candidates& stock, const std::set<Pair>& retained, Key key,
                   const ipc::CollisionMesh& mesh, const Eigen::MatrixXd& start,
                   const Eigen::MatrixXd& end)
{
    for (const auto& candidate : stock) {
        if (retained.count(key(candidate)) == 0) {
            double toi = 1;
            require(!candidate.ccd(candidate.dof(start, mesh.edges(), mesh.faces()),
                candidate.dof(end, mesh.edges(), mesh.faces()), toi),
                "Temporal bounds removed a Toolkit impact");
        }
    }
}

void test_reduction()
{
    using Sparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;
    using Vector = Eigen::VectorXd;
    constexpr int vertices = 24, dofs = 3 * vertices;
    Sparse material(dofs, dofs), hessian(dofs, dofs);
    std::vector<Eigen::Triplet<double>> edges;
    for (int v = 0; v + 1 < vertices; ++v) {
        edges.emplace_back(3 * v, 3 * (v + 1), -1.);
        edges.emplace_back(3 * (v + 1), 3 * v, -1.);
    }
    material.setFromTriplets(edges.begin(), edges.end());
    hessian.setIdentity();
    ktf::ReducedDirection prototype;
    ktf_ipc_g2_metrics metrics{};
    metrics.min_reduced_dofs = dofs;
    const Vector zeros = Vector::Zero(dofs);
    Vector gradient = Vector::Constant(dofs, 5e-7), direction;
    gradient[0] = 1.;
    auto solve = [](const Sparse& a, const Vector& g, Vector& out) {
        Eigen::MatrixXd dense(a);
        out = dense.ldlt().solve(-g);
    };
    auto mark = [](auto visit) { visit(0); };
    require(prototype.direction(hessian, material, gradient, zeros, zeros, zeros, zeros,
        direction, metrics, mark, solve), "A valid reduced solution was rejected");
    require(metrics.active_vertices == 1 && metrics.transition_vertices == 1
        && metrics.passive_vertices == vertices - 2 && metrics.min_reduced_dofs < dofs,
        "Invalid active / transition / passive partition");
    for (int v = 4; v < vertices; v += 2) {
        gradient[3 * v] = 0.04;
    }
    require(!prototype.direction(hessian, material, gradient, zeros, zeros, zeros, zeros,
        direction, metrics, mark, solve), "Reduced direction bypassed the full residual test");
}
}

int main()
{
    try {
        test_reduction();
        Eigen::MatrixXd start(6, 3);
        start << -1, -1, 0, 1, -1, 0, 0, 1, 0,
            -1, 0.38, 0.021, 1, 0.38, 0.019, 0, -1, 0.02;
        Eigen::MatrixXi edges(6, 2), faces(2, 3);
        edges << 0, 1, 1, 2, 0, 2, 3, 4, 4, 5, 3, 5;
        faces << 0, 1, 2, 3, 4, 5;
        ipc::CollisionMesh mesh(start, edges, faces);
        ipc::LBVH stock;
        ktf::AdaptiveBroad refit, temporal, stream, swept_refit;
        stream.can_vertices_collide = mesh.can_collide;
        refit.enable_refit = true;
        temporal.enable_temporal = true;
        swept_refit.enable_refit = true;
        for (int step = 0; step < 48; ++step) {
            Eigen::MatrixXd pose = start;
            pose(0, 0) += 0.003 * std::sin(step);
            pose(4, 2) += 0.001 * step;
            ipc::Candidates expected, actual;
            expected.build(mesh, pose, 0.017, &stock);
            actual.build(mesh, pose, 0.017, &refit);
            require(edge_keys(expected) == edge_keys(actual) && face_keys(expected) == face_keys(actual),
                "Refit changed the discrete candidate set");
        }
        int rejected = 0, confirmed_impacts = 0;
        for (int step = 0; step < 50; ++step) {
            Eigen::MatrixXd end = start;
            end.col(2).array() += 0.12;
            end.bottomRows(3).col(2).array() += 0.001 * (step - 25);
            end(5, 0) += 0.12;
            ipc::Candidates expected, actual;
            expected.build(mesh, start, end, 0., &stock);
            actual.build(mesh, start, end, 0., &temporal);
            const auto all_ee = edge_keys(expected), all_vf = face_keys(expected);
            ipc::Candidates updated;
            updated.build(mesh, start, end, 0., &swept_refit);
            require(edge_keys(updated) == all_ee && face_keys(updated) == all_vf,
                "Swept refit changed the swept candidate set");
            const auto kept_ee = edge_keys(actual), kept_vf = face_keys(actual);
            require(std::includes(all_ee.begin(), all_ee.end(), kept_ee.begin(), kept_ee.end())
                    && std::includes(all_vf.begin(), all_vf.end(), kept_vf.begin(), kept_vf.end()),
                "Temporal bounds introduced candidates");
            check_removed(expected.ee_candidates, kept_ee, [](const auto& c) {
                return Pair(std::minmax(c.edge0_id, c.edge1_id));
            }, mesh, start, end);
            check_removed(expected.fv_candidates, kept_vf, [](const auto& c) {
                return Pair(c.face_id, c.vertex_id);
            }, mesh, start, end);
            const double alpha = expected.compute_collision_free_stepsize(mesh, start, end, 0.);
            require(std::abs(alpha - actual.compute_collision_free_stepsize(mesh, start, end, 0.)) <= 2e-6,
                "Temporal bounds changed CCD time of impact");
            stream.build(start, end, mesh.edges(), mesh.faces(), 0.);
            const auto fused = stream.streamed_ccd(mesh, start, end);
            require(fused.ee == all_ee.size() && fused.vf == all_vf.size(),
                "Streamed CCD did not visit the original candidate set");
            require(std::abs(alpha - fused.alpha) <= 2e-6, "Streamed CCD changed time of impact");
            const auto packed = stream.collect_packed();
            require(packed.ee == all_ee.size() && packed.vf == all_vf.size(),
                "Packed CCD changed the candidate count");
            require(std::abs(alpha - stream.packed_ccd(mesh, start, end)) <= 2e-6,
                "Packed CCD changed time of impact");
            stream.release_packed();
            rejected += int(expected.size() - actual.size());
            confirmed_impacts += alpha < 1;
        }
        // Both cases traverse identical original coordinates in narrow phase.
        // The second has its first impact outside the attempted prefix.
        for (double end_z : {-0.02, -0.001}) {
            Eigen::MatrixXd end = start;
            end.bottomRows(3).col(2).setConstant(end_z);
            ipc::Candidates all;
            all.build(mesh, start, end, 0., &stock);
            double full = all.compute_collision_free_stepsize(mesh, start, end, 0.);
            for (double horizon : {0.60, 0.76, 0.80, 0.86}) {
                Eigen::MatrixXd prefix = start + horizon * (end - start);
                stream.build(start, prefix, mesh.edges(), mesh.faces(), 0.000102);
                const auto packed = stream.collect_packed();
                double limited = stream.packed_ccd(mesh, start, end, horizon);
                stream.release_packed();
                require((limited < horizon) == (full < horizon),
                    "Prefix CCD lost an impact or invented an accepted step");
                if (full < horizon) {
                    require(packed.ee > 0 && packed.vf > 0,
                        "Prefix fixture needs both candidate types");
                    require(std::abs(full - limited) <= 2e-6, "Prefix CCD changed the earlier TOI");
                }
            }
        }
        require(rejected > 0 && confirmed_impacts > 0, "Missing positive/negative CCD coverage");
        std::cout << "48 static sets, 50 swept sets, " << rejected
                  << " separated pairs and both CCD storage modes verified, " << confirmed_impacts
                  << " impact sweeps\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
