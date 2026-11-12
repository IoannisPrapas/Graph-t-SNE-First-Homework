#define _POSIX_C_SOURCE 200809L
#include "parallel.h"

#include <stddef.h>

#if HW_BACKEND == 1
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>
#elif HW_BACKEND == 2
#include <omp.h>
#elif HW_BACKEND == 3
#include <cilk/cilk.h>
#endif

#if HW_BACKEND == 1
typedef struct {
    int64_t begin;
    int64_t end;
    hw_parallel_fn function;
    void *context;
} worker_task;

static void *run_worker(void *argument)
{
    worker_task *task = (worker_task *)argument;
    for (int64_t i = task->begin; i < task->end; ++i) {
        task->function(i, task->context);
    }
    return NULL;
}
#endif

void hw_parallel_for(int64_t count, int threads,
                     hw_parallel_fn function, void *context)
{
    if (count <= 0 || function == NULL) {
        return;
    }

#if HW_BACKEND == 1
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    int workers = threads > 0 ? threads :
                  (online > 0 && online < 2147483647L ? (int)online : 1);
    if (workers < 1) workers = 1;
    if ((int64_t)workers > count) workers = (int)count;

    if (workers == 1) {
        for (int64_t i = 0; i < count; ++i) function(i, context);
        return;
    }

    pthread_t *ids = calloc((size_t)(workers - 1), sizeof(*ids));
    worker_task *tasks = calloc((size_t)workers, sizeof(*tasks));
    if (ids == NULL || tasks == NULL) {
        free(ids);
        free(tasks);
        for (int64_t i = 0; i < count; ++i) function(i, context);
        return;
    }

    int launched = 0;
    const int64_t chunk = (count + workers - 1) / workers;
    for (int t = 0; t < workers; ++t) {
        tasks[t].begin = (int64_t)t * chunk;
        tasks[t].end = tasks[t].begin + chunk;
        if (tasks[t].end > count) tasks[t].end = count;
        tasks[t].function = function;
        tasks[t].context = context;
        if (tasks[t].begin >= tasks[t].end) continue;

        if (t == workers - 1) {
            run_worker(&tasks[t]);
        } else if (pthread_create(&ids[launched], NULL,
                                  run_worker, &tasks[t]) == 0) {
            ++launched;
        } else {
            /* Resource limits should not make a computation lose work. */
            run_worker(&tasks[t]);
        }
    }

    for (int t = 0; t < launched; ++t) {
        (void)pthread_join(ids[t], NULL);
    }
    free(ids);
    free(tasks);

#elif HW_BACKEND == 2
    int workers = threads > 0 ? threads : omp_get_max_threads();
    if (workers < 1) workers = 1;
    #pragma omp parallel for schedule(static) num_threads(workers)
    for (int64_t i = 0; i < count; ++i) {
        function(i, context);
    }

#elif HW_BACKEND == 3
    (void)threads; /* Set the OpenCilk worker count with CILK_NWORKERS. */
    cilk_for (int64_t i = 0; i < count; ++i) {
        function(i, context);
    }

#else
    (void)threads;
    for (int64_t i = 0; i < count; ++i) {
        function(i, context);
    }
#endif
}

const char *hw_backend_name(void)
{
#if HW_BACKEND == 1
    return "pthreads";
#elif HW_BACKEND == 2
    return "openmp";
#elif HW_BACKEND == 3
    return "opencilk";
#else
    return "sequential";
#endif
}
