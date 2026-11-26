#include "tsne.h"
#include <stdlib.h>
#include <stdio.h>

#if defined(BACKEND_PTHREADS)
#include <pthread.h>
typedef struct {
    size_t begin;
    size_t end;
    parallel_body_fn body;
    void *context;
} pthread_chunk_t;

static void *run_pthread_chunk(void *opaque) {
    pthread_chunk_t *chunk = (pthread_chunk_t *)opaque;
    for (size_t i = chunk->begin; i < chunk->end; ++i)
        chunk->body(i, chunk->context);
    return NULL;
}
#elif defined(BACKEND_OPENMP)
#include <omp.h>
#elif defined(BACKEND_OPENCILK)
#include <cilk/cilk.h>
#endif

static int configured_threads = 1;

void parallel_set_threads(int threads) {
    configured_threads = threads > 0 ? threads : 1;
#if defined(BACKEND_OPENMP)
    omp_set_dynamic(0);
    omp_set_num_threads(configured_threads);
#elif defined(BACKEND_OPENCILK)
    /* The OpenCilk runtime reads this before its first parallel construct. */
    char value[32];
    snprintf(value, sizeof value, "%d", configured_threads);
    (void)setenv("CILK_NWORKERS", value, 1);
#endif
}

int parallel_get_threads(void) { return configured_threads; }

const char *parallel_backend_name(void) {
#if defined(BACKEND_PTHREADS)
    return "pthreads";
#elif defined(BACKEND_OPENMP)
    return "openmp";
#elif defined(BACKEND_OPENCILK)
    return "opencilk";
#else
    return "sequential";
#endif
}

void parallel_for(size_t count, parallel_body_fn body, void *context) {
    if (count == 0 || body == NULL) return;
#if defined(BACKEND_PTHREADS)
    size_t workers = (size_t)configured_threads;
    if (workers > count) workers = count;
    if (workers <= 1) {
        for (size_t i = 0; i < count; ++i) body(i, context);
        return;
    }
    pthread_t *threads = (pthread_t *)calloc(workers, sizeof(*threads));
    pthread_chunk_t *chunks = (pthread_chunk_t *)calloc(workers, sizeof(*chunks));
    unsigned char *started = (unsigned char *)calloc(workers, sizeof(*started));
    if (!threads || !chunks || !started) {
        free(threads); free(chunks); free(started);
        for (size_t i = 0; i < count; ++i) body(i, context);
        return;
    }
    for (size_t t = 0; t < workers; ++t) {
        chunks[t].begin = count * t / workers;
        chunks[t].end = count * (t + 1) / workers;
        chunks[t].body = body;
        chunks[t].context = context;
        if (pthread_create(&threads[t], NULL, run_pthread_chunk, &chunks[t]) == 0)
            started[t] = 1;
        else
            (void)run_pthread_chunk(&chunks[t]);
    }
    for (size_t t = 0; t < workers; ++t)
        if (started[t]) (void)pthread_join(threads[t], NULL);
    free(threads); free(chunks); free(started);
#elif defined(BACKEND_OPENMP)
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)count; ++i)
        body((size_t)i, context);
#elif defined(BACKEND_OPENCILK)
    cilk_for (long long i = 0; i < (long long)count; ++i)
        body((size_t)i, context);
#else
    for (size_t i = 0; i < count; ++i) body(i, context);
#endif
}
