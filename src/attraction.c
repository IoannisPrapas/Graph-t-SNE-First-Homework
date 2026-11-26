#include "attraction.h"
#include "parallel.h"

#include <math.h>
#include <stddef.h>

typedef struct {
    const graph_t *graph;
    const probabilities_t *probabilities;
    const double *embedding;
    double *force;
} attraction_context;

static void compute_one_attractive_force(int64_t node, void *opaque)
{
    attraction_context *context = opaque;
    const graph_t *graph = context->graph;
    const double *y = context->embedding;

    const double xi = y[2 * node];
    const double yi = y[2 * node + 1];
    double fx = 0.0;
    double fy = 0.0;

    for (int64_t k = graph->colptr[node];
         k < graph->colptr[node + 1]; ++k) {
        const int64_t neighbor = graph->row[k];
        const double dx = xi - y[2 * neighbor];
        const double dy = yi - y[2 * neighbor + 1];
        const double distance_squared = dx * dx + dy * dy;
        const double coefficient =
            context->probabilities->p[k] / (1.0 + distance_squared);

        fx += coefficient * dx;
        fy += coefficient * dy;
    }

    context->force[2 * node] = fx;
    context->force[2 * node + 1] = fy;
}

int compute_attraction(const graph_t *graph,
                       const probabilities_t *probabilities,
                       const double *embedding,
                       int threads,
                       double *attractive_force)
{
    if (graph == NULL || probabilities == NULL || embedding == NULL ||
        attractive_force == NULL || graph->n != probabilities->n ||
        graph->nnz != probabilities->nnz || graph->n < 0) {
        return -1;
    }

    attraction_context context = {
        graph, probabilities, embedding, attractive_force
    };
    hw_parallel_for(graph->n, threads, compute_one_attractive_force,
                    &context);
    return 0;
}
