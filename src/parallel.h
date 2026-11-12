#ifndef HW1_PARALLEL_H
#define HW1_PARALLEL_H

#include <stdint.h>

typedef void (*hw_parallel_fn)(int64_t index, void *context);

/*
 * Compile the same kernels with one of:
 *   HW_BACKEND=0  sequential
 *   HW_BACKEND=1  Pthreads
 *   HW_BACKEND=2  OpenMP
 *   HW_BACKEND=3  OpenCilk
 */
#ifndef HW_BACKEND
#define HW_BACKEND 0
#endif

void hw_parallel_for(int64_t count, int threads,
                     hw_parallel_fn function, void *context);
const char *hw_backend_name(void);

#endif
