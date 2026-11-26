#include "tsne.h"
#include <math.h>
#include <stdlib.h>

static double row_entropy(const graph_t *W, int64_t begin, int64_t end,
                          double max_weight, double beta, double *denominator) {
    double sum = 0.0;
    double weighted_log_ratio = 0.0;
    for (int64_t k = begin; k < end; ++k) {
        double ratio = W->val[k] / max_weight;
        double term = (ratio == 1.0) ? 1.0 : pow(ratio, beta);
        sum += term;
        if (term > 0.0 && ratio > 0.0)
            weighted_log_ratio += term * log(ratio);
    }
    if (denominator) *denominator = sum;
    if (sum <= 0.0) return 0.0;
    return log(sum) - beta * (weighted_log_ratio / sum);
}

typedef struct {
    const graph_t *W;
    double perplexity;
    double *beta;
    double *max_weight;
    double *denominator;
} row_context_t;

static void compute_one_row(size_t index, void *opaque) {
    row_context_t *ctx = (row_context_t *)opaque;
    const graph_t *W = ctx->W;
    int64_t i = (int64_t)index;
    int64_t begin = W->colptr[i];
    int64_t end = W->colptr[i + 1];
    int64_t degree = end - begin;
    if (degree <= 0) {
        ctx->beta[i] = 0.0;
        ctx->max_weight[i] = 0.0;
        ctx->denominator[i] = 0.0;
        return;
    }

    double maxw = W->val[begin];
    double minw = W->val[begin];
    for (int64_t k = begin + 1; k < end; ++k) {
        if (W->val[k] > maxw) maxw = W->val[k];
        if (W->val[k] < minw) minw = W->val[k];
    }
    ctx->max_weight[i] = maxw;

    if ((double)degree <= ctx->perplexity || maxw == minw) {
        ctx->beta[i] = 0.0;
        ctx->denominator[i] = (double)degree;
        return;
    }

    double target = log(fmin(ctx->perplexity, (double)degree));
    double low = 0.0;
    double high = 1.0;
    double h_high = row_entropy(W, begin, end, maxw, high, NULL);
    while (h_high > target && high < 1.0e12) {
        high *= 2.0;
        h_high = row_entropy(W, begin, end, maxw, high, NULL);
    }

    /* Entropy is monotone non-increasing in beta. */
    for (int iter = 0; iter < 100; ++iter) {
        double mid = 0.5 * (low + high);
        double h_mid = row_entropy(W, begin, end, maxw, mid, NULL);
        if (fabs(h_mid - target) < 1.0e-5) {
            low = high = mid;
            break;
        }
        if (h_mid > target) low = mid;
        else high = mid;
    }
    double beta = 0.5 * (low + high);
    double denom = 0.0;
    (void)row_entropy(W, begin, end, maxw, beta, &denom);
    ctx->beta[i] = beta;
    ctx->denominator[i] = denom;
}

static int64_t find_in_column(const graph_t *W, int64_t column, int64_t row) {
    int64_t lo = W->colptr[column];
    int64_t hi = W->colptr[column + 1];
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (W->row[mid] < row) lo = mid + 1;
        else hi = mid;
    }
    if (lo < W->colptr[column + 1] && W->row[lo] == row) return lo;
    return -1;
}

typedef struct {
    const graph_t *W;
    const double *beta;
    const double *max_weight;
    const double *denominator;
    double *P;
    int failed;
} sym_context_t;

static void symmetrize_one_column(size_t index, void *opaque) {
    sym_context_t *ctx = (sym_context_t *)opaque;
    const graph_t *W = ctx->W;
    int64_t i = (int64_t)index;
    for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; ++k) {
        int64_t j = W->row[k];
        int64_t reverse = find_in_column(W, j, i);
        if (reverse < 0 || ctx->denominator[i] <= 0.0 || ctx->denominator[j] <= 0.0) {
            ctx->P[k] = 0.0;
            __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELAXED);
            continue;
        }
        double wi = W->val[k] / ctx->max_weight[i];
        double wj = W->val[reverse] / ctx->max_weight[j];
        double p_j_given_i = (wi == 1.0) ? 1.0 : pow(wi, ctx->beta[i]);
        double p_i_given_j = (wj == 1.0) ? 1.0 : pow(wj, ctx->beta[j]);
        p_j_given_i /= ctx->denominator[i];
        p_i_given_j /= ctx->denominator[j];
        ctx->P[k] = (p_j_given_i + p_i_given_j) / (2.0 * (double)W->n);
    }
}

int compute_probabilities(const graph_t *W, double perplexity,
                          double *beta, double *P) {
    if (!W || !beta || !P || perplexity <= 0.0) return -1;
    double *max_weight = (double *)calloc((size_t)W->n, sizeof(double));
    double *denominator = (double *)calloc((size_t)W->n, sizeof(double));
    if (!max_weight || !denominator) {
        free(max_weight); free(denominator); return -1;
    }
    row_context_t row_ctx = {W, perplexity, beta, max_weight, denominator};
    parallel_for((size_t)W->n, compute_one_row, &row_ctx);

    sym_context_t sym_ctx = {W, beta, max_weight, denominator, P, 0};
    parallel_for((size_t)W->n, symmetrize_one_column, &sym_ctx);
    free(max_weight);
    free(denominator);
    return __atomic_load_n(&sym_ctx.failed, __ATOMIC_RELAXED) ? -1 : 0;
}
