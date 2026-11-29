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
KTF_IPC_API void ktf_ipc_destroy(ktf_ipc_session*);
/* Caller owns the two XYZ buffers. Their memory is never retained by the library. */
KTF_IPC_API int32_t ktf_ipc_advance(ktf_ipc_session*, const float*, float*, size_t,
                                   ktf_ipc_stats*, char*, size_t);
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
