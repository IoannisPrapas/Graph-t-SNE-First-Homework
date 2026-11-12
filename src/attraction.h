#ifndef HW1_ATTRACTION_H
#define HW1_ATTRACTION_H

#include "data.h"
#include "probability.h"

int compute_attraction(const graph_t *graph,
                       const probabilities_t *probabilities,
                       const double *embedding,
                       int threads,
                       double *attractive_force);

#endif
