#ifndef GRAPH_TSNE_H
#define GRAPH_TSNE_H

#define _POSIX_C_SOURCE 200809L
#include "data.h"
#include <stddef.h>
#include <stdint.h>

typedef void (*parallel_body_fn)(size_t index, void *context);

void parallel_set_threads(int threads);
int parallel_get_threads(void);
const char *parallel_backend_name(void);
void parallel_for(size_t count, parallel_body_fn body, void *context);

typedef struct {
    int depth;
    uint32_t grid_size;
    size_t nleaves;
    size_t nnodes;
    size_t *level_offset;
    uint64_t *point_key;
    size_t *leaf_start;
    size_t *point_order;
    size_t *count;
    double *sum_x;
    double *sum_y;
    double *center_x;
    double *center_y;
    double root_x;
    double root_y;
    double side;
} quadtree_t;

typedef struct {
    double probabilities;
    double attraction;
    double tree_build;
    double centers;
    double walk;
    double exact_repulsion;
    double gradient;
    double total_compute;
} timings_t;

int compute_probabilities(const graph_t *W, double perplexity,
                          double *beta, double *P);
void compute_attraction(const graph_t *W, const state_t *S,
                        const double *P, double *Fattr);
int quadtree_build(const state_t *S, int target_leaf_size, quadtree_t *tree);
void quadtree_compute_centers(const state_t *S, quadtree_t *tree);
void quadtree_free(quadtree_t *tree);
int compute_barnes_hut(const state_t *S, const quadtree_t *tree,
                       double theta, double *Frep, double *Z,
                       double *mean_visits, size_t *max_visits);
int compute_exact_repulsion(const state_t *S, double *Frep, double *Z);
void assemble_gradient(int64_t n, const double *Fattr,
                       const double *Frep, double *gradient);

#endif
