#ifndef KTF_IPC_BRIDGE_H
#define KTF_IPC_BRIDGE_H

#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32) && defined(KTF_IPC_BUILD)
#define KTF_IPC_API __declspec(dllexport)
#else
#define KTF_IPC_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define KTF_IPC_ABI_VERSION 1u
typedef struct ktf_ipc_session ktf_ipc_session;

typedef struct ktf_ipc_geometry {
    const float* rest;
    const float* mobility;
    size_t vertices;
    const uint32_t* links;
    size_t link_count;
    const uint32_t* chest;
    size_t chest_count;
    const uint32_t* limb;
    size_t limb_count;
    uint32_t threads;
    uint32_t tissue;
} ktf_ipc_geometry;

typedef struct ktf_ipc_volume_stats {
    double median_abs, p95_abs, min_ratio;
    uint64_t inverted;
    uint32_t present;
} ktf_ipc_volume_stats;

typedef struct ktf_ipc_stats {
    double math_ms, contact_ms, derivative_ms, linear_ms, ccd_ms, search_ms, boundary_ms, wait_ms;
    double rms, gap, residual;
    uint64_t contacts, vv, ev, fv, ee, friction, steps, trials;
    uint64_t boundary_copy_bytes, tracked_buffer_growths;
    uint32_t threads, peak_tasks;
    ktf_ipc_volume_stats volume_input, volume_output;
} ktf_ipc_stats;

KTF_IPC_API uint32_t ktf_ipc_version(void);
KTF_IPC_API int32_t ktf_ipc_create(const ktf_ipc_geometry*, ktf_ipc_session**, char*, size_t);
/* Optional extension. Configure once before advance; rejects intersecting rest meshes. */
KTF_IPC_API int32_t ktf_ipc_use_whole_shell(
    ktf_ipc_session*, const uint32_t* triangles, size_t triangle_count, char*, size_t);
/* A session has one calling owner. Destroy only after any synchronous call returns. */
KTF_IPC_API void ktf_ipc_destroy(ktf_ipc_session*);
/* Caller owns the two XYZ buffers. Their memory is never retained by the library. */
KTF_IPC_API int32_t ktf_ipc_advance(ktf_ipc_session*, const float*, float*, size_t,
                                   ktf_ipc_stats*, char*, size_t);
/* Optional ABI 1 extension. The original entry point and all its layouts stay valid. */
#define KTF_IPC_PROFILE_PHASES 12
#define KTF_IPC_BASELINE_SPARSE 1u
#define KTF_IPC_PARALLEL_PCG 2u
#define KTF_IPC_REFIT 4u
#define KTF_IPC_TEMPORAL 8u
#define KTF_IPC_STREAM_CCD 16u
#define KTF_IPC_PACKED_CCD 32u
#define KTF_IPC_SWEPT_REFIT 64u
#define KTF_IPC_PREFIX_CCD 128u
#define KTF_IPC_REDUCED_DIRECTION 256u
#define KTF_IPC_VERIFY_PREFIX 512u
#define KTF_IPC_ADAPTIVE_PREFIX 1024u
KTF_IPC_API uint32_t ktf_ipc_stage_g(void);
typedef struct ktf_ipc_g2_metrics {
    uint64_t full_dofs, min_reduced_dofs, peak_reduced_nnz;
    uint64_t active_vertices, transition_vertices, passive_vertices;
    uint64_t reduced_attempts, reduced_accepted, prefix_attempts, prefix_accepted;
} ktf_ipc_g2_metrics;
KTF_IPC_API int32_t ktf_ipc_get_g2_metrics(const ktf_ipc_session*, ktf_ipc_g2_metrics*);
typedef int32_t (*ktf_ipc_cancel)(void*);
typedef struct ktf_ipc_ccd_batch {
    uint64_t candidates, edge_edge, face_vertex, candidate_bytes;
    uint64_t rss_before, rss_after_broad, rss_after_narrow;
    double broad_ms, narrow_ms, alpha;
} ktf_ipc_ccd_batch;
typedef struct ktf_ipc_profile {
    /* Broad, discrete narrow, swept narrow, energy, gradient, Hessian, assembly,
       preconditioner, PCG, line search, validation, remainder. */
    double phase_ms[KTF_IPC_PROFILE_PHASES];
    double process_cpu_ms;
    uint64_t ccd_batches, ccd_stencils, peak_ccd_candidates, peak_candidate_bytes;
    uint64_t ccd_output_allocations, pcg_iterations, iterations;
    uint64_t peak_rss_before_broad, peak_rss_after_broad, peak_rss_after_ccd;
    uint64_t hessian_peak_nnz, hessian_growths;
    ktf_ipc_ccd_batch batches[16];
} ktf_ipc_profile;

/* Callback is invoked on the calling thread at safe boundaries. 2 means cancelled. */
KTF_IPC_API int32_t ktf_ipc_advance_profiled(
    ktf_ipc_session*, const float*, float*, size_t, ktf_ipc_stats*, ktf_ipc_profile*,
    uint32_t, ktf_ipc_cancel, void*, char*, size_t);
/*
 * Test-only diagnostic at a supplied state. No physical history is changed.
 * scalars has 4 entries (barrier, friction, CCD alpha, normal-contact count).
 * vectors has 4 * 3 * vertices entries (two gradients and two Hessian products).
 */
KTF_IPC_API int32_t ktf_ipc_probe(ktf_ipc_session*, const float*, const float*, const double*,
                                size_t, double*, double*, char*, size_t);

#ifdef __cplusplus
}
#endif
#endif
