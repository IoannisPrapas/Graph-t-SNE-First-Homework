#define _POSIX_C_SOURCE 200809L
#include "tsne.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        perror("clock_gettime");
        exit(1);
    }
    return (double)t.tv_sec + 1.0e-9 * (double)t.tv_nsec;
}

static const char *base_name(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

static void shuffle_indices(size_t *indices, size_t n) {
    uint64_t seed = UINT64_C(0x6a09e667f3bcc909);
    for (size_t i = 0; i < n; ++i) indices[i] = i;
    for (size_t i = n; i > 1; --i) {
        size_t j = (size_t)(rng_next(&seed) % i);
        size_t tmp = indices[i - 1];
        indices[i - 1] = indices[j];
        indices[j] = tmp;
    }
}

static int parse_sizes(const char *text, size_t **sizes_out, size_t *count_out) {
    char *copy = strdup(text);
    if (!copy) return -1;
    size_t capacity = 16, count = 0;
    size_t *sizes = malloc(capacity * sizeof(*sizes));
    if (!sizes) { free(copy); return -1; }

    char *save = NULL;
    for (char *token = strtok_r(copy, ",", &save);
         token != NULL; token = strtok_r(NULL, ",", &save)) {
        char *end = NULL;
        errno = 0;
        unsigned long long value = strtoull(token, &end, 10);
        if (errno || end == token || *end != '\0' || value < 2) {
            fprintf(stderr, "invalid sample size: %s\n", token);
            free(copy); free(sizes); return -1;
        }
        if (count == capacity) {
            capacity *= 2;
            size_t *grown = realloc(sizes, capacity * sizeof(*sizes));
            if (!grown) { free(copy); free(sizes); return -1; }
            sizes = grown;
        }
        sizes[count++] = (size_t)value;
    }
    free(copy);
    if (count == 0) { free(sizes); return -1; }

    /* Sort ascending and remove duplicates. */
    for (size_t i = 1; i < count; ++i) {
        size_t value = sizes[i], j = i;
        while (j > 0 && sizes[j - 1] > value) {
            sizes[j] = sizes[j - 1];
            --j;
        }
        sizes[j] = value;
    }
    size_t unique = 0;
    for (size_t i = 0; i < count; ++i)
        if (unique == 0 || sizes[i] != sizes[unique - 1])
            sizes[unique++] = sizes[i];

    *sizes_out = sizes;
    *count_out = unique;
    return 0;
}

static int append_result(const char *out_path, const char *graph,
                         int threads, int rep, size_t n, double theta,
                         int leaf_size, double tree_s, double centers_s,
                         double walk_s, double exact_s) {
    int fresh = 0;
    FILE *check = fopen(out_path, "r");
    if (!check) fresh = 1;
    else fclose(check);

    FILE *f = fopen(out_path, "a");
    if (!f) { perror(out_path); return -1; }
    if (fresh) {
        fprintf(f, "graph,backend,threads,rep,n,theta,leaf_size,"
                   "tree_s,centers_s,walk_s,bh_total_s,exact_s\n");
    }
    fprintf(f, "%s,%s,%d,%d,%zu,%.9g,%d,%.9g,%.9g,%.9g,%.9g,%.9g\n",
            graph, parallel_backend_name(), threads, rep, n, theta,
            leaf_size, tree_s, centers_s, walk_s,
            tree_s + centers_s + walk_s, exact_s);
    if (fclose(f) != 0) { perror("closing output"); return -1; }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
            "usage: %s data/GRAPH [--threads N] [--sizes a,b,c] "
            "[--reps N] [--theta X] [--leaf-size N] "
            "[--out results/repulsion_crossover.csv]\n", argv[0]);
        return 2;
    }

    const char *base = argv[1];
    const char *sizes_text = "128,256,512,1024,2048,4096,8192,16384,32768,38547";
    const char *out_path = "results/repulsion_crossover.csv";
    int threads = 1, reps = 3, leaf_size = 8;
    double theta = 0.5;

    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sizes") && i + 1 < argc)
            sizes_text = argv[++i];
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc)
            reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--theta") && i + 1 < argc)
            theta = atof(argv[++i]);
        else if (!strcmp(argv[i], "--leaf-size") && i + 1 < argc)
            leaf_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc)
            out_path = argv[++i];
        else {
            fprintf(stderr, "unknown or incomplete option: %s\n", argv[i]);
            return 2;
        }
    }
    if (threads < 1 || reps < 1 || leaf_size < 1 || theta < 0.0) {
        fprintf(stderr, "threads, reps and leaf size must be positive; theta nonnegative\n");
        return 2;
    }

    size_t *sizes = NULL, size_count = 0;
    if (parse_sizes(sizes_text, &sizes, &size_count) != 0) {
        fprintf(stderr, "failed to parse --sizes list\n");
        return 2;
    }

    parallel_set_threads(threads);
    state_t full = {0};
    if (read_state(base, &full) != 0) {
        fprintf(stderr, "failed to read initial coordinates from %s-Y0.mat\n", base);
        free(sizes);
        return 1;
    }
    size_t full_n = (size_t)full.n;
    size_t *indices = malloc(full_n * sizeof(*indices));
    if (!indices) { perror("indices"); free(full.Y0); free(sizes); return 1; }
    shuffle_indices(indices, full_n);

    printf("Repulsion crossover benchmark: graph=%s backend=%s threads=%d "
           "theta=%.3f leaf_size=%d reps=%d\n",
           base_name(base), parallel_backend_name(), threads, theta, leaf_size, reps);
    printf("Using deterministic random subsets of the supplied Y0 coordinates.\n");

    for (size_t si = 0; si < size_count; ++si) {
        size_t n = sizes[si];
        if (n > full_n) {
            fprintf(stderr, "sample size %zu exceeds graph size %zu; skipping\n", n, full_n);
            continue;
        }

        state_t sample = {0};
        sample.n = (int64_t)n;
        sample.u = full.u;
        sample.theta = theta;
        sample.Y0 = malloc(2 * n * sizeof(*sample.Y0));
        double *F = malloc(2 * n * sizeof(*F));
        if (!sample.Y0 || !F) {
            perror("allocating sample buffers");
            free(sample.Y0); free(F); free(indices);
            free(full.Y0); free(sizes);
            return 1;
        }
        for (size_t i = 0; i < n; ++i) {
            size_t source = indices[i];
            sample.Y0[2 * i] = full.Y0[2 * source];
            sample.Y0[2 * i + 1] = full.Y0[2 * source + 1];
        }

        quadtree_t tree = {0};
        for (int rep = 1; rep <= reps; ++rep) {
            double exact_s = 0.0, tree_s = 0.0, centers_s = 0.0, walk_s = 0.0;
            double Z = 0.0, mean_visits = 0.0;
            size_t max_visits = 0;

            /* Alternate order to reduce systematic order/cache bias. */
            if (rep % 2 == 1) {
                double t = now_seconds();
                if (compute_exact_repulsion(&sample, F, &Z) != 0) {
                    fprintf(stderr, "exact repulsion failed at n=%zu\n", n);
                    return 1;
                }
                exact_s = now_seconds() - t;

                t = now_seconds();
                if (quadtree_build(&sample, leaf_size, &tree) != 0) {
                    fprintf(stderr, "quadtree build failed at n=%zu\n", n);
                    return 1;
                }
                tree_s = now_seconds() - t;
                t = now_seconds();
                quadtree_compute_centers(&sample, &tree);
                centers_s = now_seconds() - t;
                t = now_seconds();
                if (compute_barnes_hut(&sample, &tree, theta, F, &Z,
                                       &mean_visits, &max_visits) != 0) {
                    fprintf(stderr, "Barnes-Hut repulsion failed at n=%zu\n", n);
                    return 1;
                }
                walk_s = now_seconds() - t;
                quadtree_free(&tree);
            } else {
                double t = now_seconds();
                if (quadtree_build(&sample, leaf_size, &tree) != 0) return 1;
                tree_s = now_seconds() - t;
                t = now_seconds();
                quadtree_compute_centers(&sample, &tree);
                centers_s = now_seconds() - t;
                t = now_seconds();
                if (compute_barnes_hut(&sample, &tree, theta, F, &Z,
                                       &mean_visits, &max_visits) != 0) return 1;
                walk_s = now_seconds() - t;
                quadtree_free(&tree);

                t = now_seconds();
                if (compute_exact_repulsion(&sample, F, &Z) != 0) return 1;
                exact_s = now_seconds() - t;
            }

            if (append_result(out_path, base_name(base), threads, rep, n,
                              theta, leaf_size, tree_s, centers_s, walk_s,
                              exact_s) != 0) {
                free(sample.Y0); free(F); free(indices);
                free(full.Y0); free(sizes);
                return 1;
            }
            printf("n=%zu rep=%d exact=%.6f ms bh=%.6f ms\n",
                   n, rep, exact_s * 1000.0,
                   (tree_s + centers_s + walk_s) * 1000.0);
        }
        free(sample.Y0);
        free(F);
    }

    free(indices);
    free(full.Y0);
    free(sizes);
    printf("Saved results to %s\n", out_path);
    return 0;
}
