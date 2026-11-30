#pragma once

#include "bridge.h"
#include <Eigen/Sparse>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace ktf {
// KTF-DESIGN KTF-032: each passive aggregate shares an increment, not a
// position. Restriction is the transpose of prolongation, so assembled force
// and stiffness still cross the active/passive boundary.
class ReducedDirection {
    using Sparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;
    using Vector = Eigen::VectorXd;
    enum Region : uint8_t { passive, transition, active };
    std::vector<Region> region, previous_region;
    std::vector<int> aggregate;
    Sparse reduced;
    std::vector<Eigen::Triplet<double>> terms;
    Vector rhs, coarse, residual;

public:
    void begin_step() { previous_region.clear(); }

    template<class ContactVertices, class Solve>
    bool direction(const Sparse& hessian, const Sparse& material, const Vector& gradient,
                   const Vector& x, const Vector& support, const Vector& last,
                   const Vector& previous, Vector& out, ktf_ipc_g2_metrics& stats,
                   ContactVertices&& contacts, Solve&& solve)
    {
        const int vertices = int(gradient.size() / 3);
        region.assign(vertices, passive);
        previous_region.resize(vertices, passive);
        const double force = std::max(1e-6, 0.05 * gradient.cwiseAbs().maxCoeff());
        for (int vertex = 0; vertex < vertices; ++vertex) {
            const int i = 3 * vertex;
            const double release = previous_region[vertex] == active ? 0.5 : 1.;
            if (gradient.segment<3>(i).cwiseAbs().maxCoeff() >= release * force
                || (x.segment<3>(i) - support.segment<3>(i)).squaredNorm() > release * 0.000036
                || (support.segment<3>(i) - last.segment<3>(i)).squaredNorm() > release * 0.000036
                || (last.segment<3>(i) - previous.segment<3>(i)).squaredNorm() > release * 0.000016) {
                region[vertex] = active;
            }
        }
        contacts([&](int vertex) { region[vertex] = active; });
        for (int vertex = 0; vertex < vertices; ++vertex) {
            if (region[vertex] != active) {
                continue;
            }
            for (Sparse::InnerIterator it(material, 3 * vertex); it; ++it) {
                auto& neighbor = region[it.col() / 3];
                if (neighbor == passive) {
                    neighbor = transition;
                }
            }
        }
        previous_region = region;
        stats.active_vertices = std::count(region.begin(), region.end(), active);
        stats.transition_vertices = std::count(region.begin(), region.end(), transition);
        stats.passive_vertices = vertices - stats.active_vertices - stats.transition_vertices;

        aggregate.assign(vertices, -1);
        int groups = 0;
        for (int vertex = 0; vertex < vertices; ++vertex) {
            if (aggregate[vertex] >= 0) {
                continue;
            }
            aggregate[vertex] = groups++;
            if (region[vertex] != passive) {
                continue;
            }
            int members = 1;
            for (Sparse::InnerIterator it(material, 3 * vertex); it && members < 5; ++it) {
                const int neighbor = int(it.col() / 3);
                if (region[neighbor] == passive && aggregate[neighbor] < 0) {
                    aggregate[neighbor] = aggregate[vertex];
                    ++members;
                }
            }
        }
        const int dofs = 3 * groups;
        const int full = int(gradient.size());
        if (dofs > 0.75 * full) {
            return false;
        }
        ++stats.reduced_attempts;
        stats.min_reduced_dofs = std::min(stats.min_reduced_dofs, uint64_t(dofs));
        const auto index = [&](int i) { return 3 * aggregate[i / 3] + i % 3; };
        rhs.setZero(dofs);
        terms.clear();
        for (int row = 0; row < full; ++row) {
            const int dst = index(row);
            rhs[dst] += gradient[row];
            for (Sparse::InnerIterator it(hessian, row); it; ++it) {
                terms.emplace_back(dst, index(int(it.col())), it.value());
            }
        }
        reduced.resize(dofs, dofs);
        reduced.setFromTriplets(terms.begin(), terms.end());
        stats.peak_reduced_nnz = std::max(stats.peak_reduced_nnz, uint64_t(reduced.nonZeros()));
        solve(reduced, rhs, coarse);
        out.resize(full);
        for (int row = 0; row < full; ++row) {
            out[row] = coarse[index(row)];
        }
        residual = hessian * out + gradient;
        // KTF-INVARIANT: accept only at the original full-space PCG tolerance.
        // All nonlinear energies, line search and collision checks still run.
        if (!(residual.squaredNorm() <= 0.0004 * gradient.squaredNorm())) {
            return false;
        }
        ++stats.reduced_accepted;
        return true;
    }
};
}
