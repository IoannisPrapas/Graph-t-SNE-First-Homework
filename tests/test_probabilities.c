#include "attraction.h"
#include "probability.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int nearly_equal(double a, double b, double tolerance)
{
    return fabs(a - b) <= tolerance;
}

static int test_uniform_triangle(void)
{
    /* CSC for an undirected, equally weighted triangle. */
    const int64_t colptr[] = {0, 2, 4, 6};
    const int64_t row[] = {1, 2, 0, 2, 0, 1};
    const double value[] = {1, 1, 1, 1, 1, 1};
    graph_t graph = {3, 6, (int64_t *)colptr, (int64_t *)row,
                     (double *)value, NULL};
    probabilities_t probabilities = {0};

    if (compute_probabilities(&graph, 10.0, 1, &probabilities) != 0) {
        fprintf(stderr, "triangle: probability calculation failed\n");
        return 1;
    }

    double sum = 0.0;
    int failed = 0;
    for (int64_t k = 0; k < graph.nnz; ++k) {
        sum += probabilities.p[k];
        if (!nearly_equal(probabilities.p[k], 1.0 / 6.0, 1.0e-14))
            failed = 1;
    }
    for (int64_t i = 0; i < graph.n; ++i) {
        if (probabilities.beta[i] != 0.0) failed = 1;
    }
    if (!nearly_equal(sum, 1.0, 1.0e-14)) failed = 1;

    const double embedding[] = {0, 0, 1, 0, 0, 1};
    double force[6] = {0};
    if (compute_attraction(&graph, &probabilities, embedding, 1, force) != 0)
        failed = 1;
    for (int i = 0; i < 6; ++i) {
        if (!isfinite(force[i])) failed = 1;
    }

    free_probabilities(&probabilities);
    if (failed) fprintf(stderr, "triangle: unexpected probabilities/forces\n");
    return failed;
}

static int test_weighted_star(void)
{
    /*
     * CSC for a four-node star. Node 0 has weights 1,2,4 and target
     * perplexity 2; the three degree-one rows are uniform.
     */
    const int64_t colptr[] = {0, 3, 4, 5, 6};
    const int64_t row[] = {1, 2, 3, 0, 0, 0};
    const double value[] = {1, 2, 4, 1, 2, 4};
    graph_t graph = {4, 6, (int64_t *)colptr, (int64_t *)row,
                     (double *)value, NULL};
    probabilities_t probabilities = {0};

    if (compute_probabilities(&graph, 2.0, 1, &probabilities) != 0) {
        fprintf(stderr, "star: probability calculation failed\n");
        return 1;
    }

    double entropy = 0.0;
    for (int64_t k = colptr[0]; k < colptr[1]; ++k) {
        const double p = probabilities.conditional[k];
        if (p > 0.0) entropy -= p * log(p);
    }

    int failed = 0;
    if (!(probabilities.beta[0] > 0.0)) failed = 1;
    if (!nearly_equal(entropy, log(2.0), 1.0e-5)) failed = 1;
    for (int64_t i = 1; i < 4; ++i) {
        if (probabilities.beta[i] != 0.0) failed = 1;
    }

    double sum = 0.0;
    for (int64_t k = 0; k < graph.nnz; ++k) sum += probabilities.p[k];
    if (!nearly_equal(sum, 1.0, 1.0e-14)) failed = 1;

    /* Every directed entry must equal its reverse entry. */
    const int64_t reverse[] = {3, 4, 5, 0, 1, 2};
    for (int64_t k = 0; k < graph.nnz; ++k) {
        if (!nearly_equal(probabilities.p[k],
                          probabilities.p[reverse[k]], 1.0e-14))
            failed = 1;
    }

    free_probabilities(&probabilities);
    if (failed) fprintf(stderr, "star: bisection/symmetrization check failed\n");
    return failed;
}

int main(void)
{
    int failed = 0;
    failed |= test_uniform_triangle();
    failed |= test_weighted_star();

    if (failed) return EXIT_FAILURE;
    puts("probability and attraction unit tests passed");
    return EXIT_SUCCESS;
}
