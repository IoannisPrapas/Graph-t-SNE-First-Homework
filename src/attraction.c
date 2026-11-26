#include "tsne.h"

typedef struct {
    const graph_t *W;
    const state_t *S;
    const double *P;
    double *Fattr;
} attraction_context_t;

static void attraction_one_node(size_t index, void *opaque) {
    attraction_context_t *ctx = (attraction_context_t *)opaque;
    int64_t i = (int64_t)index;
    double xi = ctx->S->Y0[2 * i];
    double yi = ctx->S->Y0[2 * i + 1];
    double fx = 0.0, fy = 0.0;
    for (int64_t k = ctx->W->colptr[i]; k < ctx->W->colptr[i + 1]; ++k) {
        int64_t j = ctx->W->row[k];
        double dx = xi - ctx->S->Y0[2 * j];
        double dy = yi - ctx->S->Y0[2 * j + 1];
        double d2 = dx * dx + dy * dy;
        double a = ctx->P[k] / (1.0 + d2);
        fx += a * dx;
        fy += a * dy;
    }
    ctx->Fattr[2 * i] = fx;
    ctx->Fattr[2 * i + 1] = fy;
}

void compute_attraction(const graph_t *W, const state_t *S,
                        const double *P, double *Fattr) {
    attraction_context_t ctx = {W, S, P, Fattr};
    parallel_for((size_t)W->n, attraction_one_node, &ctx);
}
