#include "probability.h"
#include "parallel.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BISECTION_MAX_STEPS 100
#define BETA_MAX 1.0e12

static double row_entropy(const graph_t *graph, int64_t node,
                          double max_weight, double beta)
{
    const int64_t begin = graph->colptr[node];
    const int64_t end = graph->colptr[node + 1];
    double sum = 0.0;
    double weighted_log_ratio = 0.0;

    for (int64_t k = begin; k < end; ++k) {
        const double log_ratio = log(graph->val[k] / max_weight);
        const double scaled = exp(beta * log_ratio);
        sum += scaled;
        weighted_log_ratio += scaled * log_ratio;
    }

    if (sum <= 0.0) return 0.0;
    return log(sum) - beta * (weighted_log_ratio / sum);
}

static void compute_one_conditional_row(int64_t node, void *opaque)
{
    struct row_context {
        const graph_t *graph;
        double perplexity;
        double *beta;
        double *conditional;
    };
    struct row_context *context = opaque;
    const graph_t *graph = context->graph;

    const int64_t begin = graph->colptr[node];
    const int64_t end = graph->colptr[node + 1];
    const int64_t degree = end - begin;

    context->beta[node] = 0.0;
    if (degree <= 0) return;

    double max_weight = 0.0;
    int all_equal = 1;
    const double first_weight = graph->val[begin];

    for (int64_t k = begin; k < end; ++k) {
        if (graph->val[k] > max_weight) max_weight = graph->val[k];
        if (graph->val[k] != first_weight) all_equal = 0;
    }

    /* The assignment specifies a uniform row in both of these cases. */
    if (context->perplexity >= (double)degree || all_equal) {
        const double uniform = 1.0 / (double)degree;
        for (int64_t k = begin; k < end; ++k) {
            context->conditional[k] = uniform;
        }
        return;
    }

    const double target_entropy =
        log(context->perplexity < (double)degree
                ? context->perplexity : (double)degree);

    double low = 0.0;
    double high = 1.0;
    double high_entropy = row_entropy(graph, node, max_weight, high);

    while (high_entropy > target_entropy && high < BETA_MAX) {
        high *= 2.0;
        high_entropy = row_entropy(graph, node, max_weight, high);
    }

    double beta = 0.5 * (low + high);
    for (int step = 0; step < BISECTION_MAX_STEPS; ++step) {
        beta = 0.5 * (low + high);
        const double entropy =
            row_entropy(graph, node, max_weight, beta);

        if (fabs(entropy - target_entropy) < 1.0e-5) break;
        if (entropy > target_entropy) {
            low = beta;
        } else {
            high = beta;
        }
    }

    /* Recompute the normalized conditional probabilities for this beta. */
    double sum = 0.0;
    for (int64_t k = begin; k < end; ++k) {
        const double log_ratio = log(graph->val[k] / max_weight);
        const double weight = exp(beta * log_ratio);
        context->conditional[k] = weight;
        sum += weight;
    }

    /* max_weight contributes exp(0) = 1, so sum must be positive. */
    if (sum > 0.0) {
        for (int64_t k = begin; k < end; ++k) {
            context->conditional[k] /= sum;
        }
    }

    context->beta[node] = beta;
}

static int64_t find_row_in_column(const graph_t *graph,
                                  int64_t column, int64_t sought_row)
{
    int64_t low = graph->colptr[column];
    int64_t high = graph->colptr[column + 1];

    /* MATLAB sparse matrices use sorted row indices within each column. */
    while (low < high) {
        const int64_t middle = low + (high - low) / 2;
        const int64_t row = graph->row[middle];
        if (row < sought_row) low = middle + 1;
        else high = middle;
    }

    if (low < graph->colptr[column + 1] &&
        graph->row[low] == sought_row) {
        return low;
    }

    /* Defensive fallback for a reader that supplies an unsorted column. */
    for (int64_t k = graph->colptr[column];
         k < graph->colptr[column + 1]; ++k) {
        if (graph->row[k] == sought_row) return k;
    }
    return -1;
}

typedef struct {
    const graph_t *graph;
    const double *conditional;
    double *symmetric;
    int64_t *reverse;
    int failed;
} symmetry_context;

static void compute_reverse_edges(int64_t column, void *opaque)
{
    symmetry_context *context = opaque;
    const graph_t *graph = context->graph;

    for (int64_t k = graph->colptr[column];
         k < graph->colptr[column + 1]; ++k) {
        const int64_t neighbor = graph->row[k];
        const int64_t reverse =
            find_row_in_column(graph, neighbor, column);
        context->reverse[k] = reverse;
        if (reverse < 0) {
            __atomic_store_n(&context->failed, 1, __ATOMIC_RELAXED);
        }
    }
}

static void symmetrize_one_column(int64_t column, void *opaque)
{
    symmetry_context *context = opaque;
    const graph_t *graph = context->graph;
    const double denominator = 2.0 * (double)graph->n;

    for (int64_t k = graph->colptr[column];
         k < graph->colptr[column + 1]; ++k) {
        const int64_t reverse = context->reverse[k];
        if (reverse >= 0) {
            context->symmetric[k] =
                (context->conditional[k] +
                 context->conditional[reverse]) / denominator;
        }
    }
}

int compute_probabilities(const graph_t *graph, double perplexity,
                          int threads, probabilities_t *result)
{
    if (graph == NULL || result == NULL || graph->n < 0 ||
        graph->nnz < 0 || graph->colptr == NULL ||
        graph->row == NULL || graph->val == NULL ||
        !isfinite(perplexity) || perplexity <= 0.0) {
        return -1;
    }

    memset(result, 0, sizeof(*result));
    result->n = graph->n;
    result->nnz = graph->nnz;

    result->beta = calloc((size_t)graph->n, sizeof(*result->beta));
    result->conditional =
        calloc((size_t)graph->nnz, sizeof(*result->conditional));
    result->p = calloc((size_t)graph->nnz, sizeof(*result->p));
    int64_t *reverse =
        malloc((size_t)graph->nnz * sizeof(*reverse));

    if ((graph->n > 0 && result->beta == NULL) ||
        (graph->nnz > 0 &&
         (result->conditional == NULL || result->p == NULL ||
          reverse == NULL))) {
        free(reverse);
        free_probabilities(result);
        return -1;
    }

    struct row_context {
        const graph_t *graph;
        double perplexity;
        double *beta;
        double *conditional;
    } row_data = {graph, perplexity, result->beta, result->conditional};

    hw_parallel_for(graph->n, threads, compute_one_conditional_row,
                    &row_data);

    symmetry_context context = {
        graph, result->conditional, result->p, reverse, 0
    };
    hw_parallel_for(graph->n, threads, compute_reverse_edges, &context);

    if (__atomic_load_n(&context.failed, __ATOMIC_RELAXED)) {
        free(reverse);
        free_probabilities(result);
        return -2; /* W must have a symmetric sparsity pattern. */
    }

    hw_parallel_for(graph->n, threads, symmetrize_one_column, &context);
    free(reverse);
    return 0;
}

void free_probabilities(probabilities_t *probabilities)
{
    if (probabilities == NULL) return;
    free(probabilities->beta);
    free(probabilities->conditional);
    free(probabilities->p);
    memset(probabilities, 0, sizeof(*probabilities));
}
