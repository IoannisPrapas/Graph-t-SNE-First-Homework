#ifndef HW1_PROBABILITY_H
#define HW1_PROBABILITY_H

#include "data.h"

typedef struct {
    int64_t n;
    int64_t nnz;
    double *beta;         /* one value per node */
    double *conditional;  /* p_(j|i), in the same CSC order as W */
    double *p;            /* symmetrized p_ij, same CSC order as W */
} probabilities_t;

int compute_probabilities(const graph_t *graph, double perplexity,
                          int threads, probabilities_t *result);
void free_probabilities(probabilities_t *probabilities);

#endif
