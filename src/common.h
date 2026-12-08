

#ifndef COMMON_H
#define COMMON_H

#include "stdlib.h"
#include "string.h"

#define RNN_INLINE inline
#define OPUS_INLINE inline


/* Build options of this fork (see README). Each is 0 by default, which
   builds the code of RNNoise 0.1.1. Define them as 1 in config.h or on the
   command line. */

/** Keep the arithmetic of each frame in single precision. The output
    differs slightly from that of RNNoise 0.1.1. */
#ifndef RNNOISE_SINGLE_PRECISION
#define RNNOISE_SINGLE_PRECISION 0
#endif

/** Use buffers of a fixed size in place of variable length arrays, and
    no recursion, so that the stack needed can be found by analysis. */
#ifndef RNNOISE_FIXED_STACK
#define RNNOISE_FIXED_STACK 0
#endif

/** Do each transform of a real signal with a complex FFT of half the
    size. About half the work, for an output which differs from that of
    RNNoise 0.1.1 only by rounding. */
#ifndef RNNOISE_REAL_FFT
#define RNNOISE_REAL_FFT 0
#endif

/** Take the window, the DCT, the FFT and the positions of the bins within
    the bands from the constant tables of rnnoise_tables.c. Without it they
    are computed, in double precision, at the first call. */
#ifndef RNNOISE_CONST_TABLES
#define RNNOISE_CONST_TABLES 0
#endif

/** Use no dynamic memory. The caller allocates the DenoiseState of
    denoise.h and calls rnnoise_init(): there is no rnnoise_create() or
    rnnoise_destroy(). Needs RNNOISE_CONST_TABLES. Do not build
    rnn_reader.c, which allocates the models it reads. */
#ifndef RNNOISE_STATIC_ALLOC
#define RNNOISE_STATIC_ALLOC 0
#endif

#if RNNOISE_STATIC_ALLOC && !RNNOISE_CONST_TABLES
#error "RNNOISE_STATIC_ALLOC needs RNNOISE_CONST_TABLES"
#endif

/** Use less memory for each frame: the transforms work in the buffers of
    their results, the gains of the bands are applied without an array of
    them, and the state loses a copy of the last frame and a buffer which
    was not used. About half the stack. Needs RNNOISE_REAL_FFT, and gives
    its output. */
#ifndef RNNOISE_LOW_MEMORY
#define RNNOISE_LOW_MEMORY 0
#endif

#if RNNOISE_LOW_MEMORY && !RNNOISE_REAL_FFT
#error "RNNOISE_LOW_MEMORY needs RNNOISE_REAL_FFT"
#endif

#if RNNOISE_SINGLE_PRECISION
/* A floating constant of type float, where one of type double would make
   the expression around it double */
#define RNN_FLT(x) x##f
#define rnn_sqrt(x) sqrtf(x)
#define rnn_log10(x) log10f(x)
#define rnn_floor(x) floorf(x)
#else
#define RNN_FLT(x) x
#define rnn_sqrt(x) sqrt(x)
#define rnn_log10(x) log10(x)
#define rnn_floor(x) floor(x)
#endif


/** RNNoise wrapper for malloc(). To do your own dynamic allocation, all you need t
o do is replace this function and rnnoise_free */
#ifndef OVERRIDE_RNNOISE_ALLOC
static RNN_INLINE void *rnnoise_alloc (size_t size)
{
   return malloc(size);
}
#endif

/** RNNoise wrapper for free(). To do your own dynamic allocation, all you need to do is replace this function and rnnoise_alloc */
#ifndef OVERRIDE_RNNOISE_FREE
static RNN_INLINE void rnnoise_free (void *ptr)
{
   free(ptr);
}
#endif

/** Copy n elements from src to dst. The 0* term provides compile-time type checking  */
#ifndef OVERRIDE_RNN_COPY
#define RNN_COPY(dst, src, n) (memcpy((dst), (src), (n)*sizeof(*(dst)) + 0*((dst)-(src)) ))
#endif

/** Copy n elements from src to dst, allowing overlapping regions. The 0* term
    provides compile-time type checking */
#ifndef OVERRIDE_RNN_MOVE
#define RNN_MOVE(dst, src, n) (memmove((dst), (src), (n)*sizeof(*(dst)) + 0*((dst)-(src)) ))
#endif

/** Set n elements of dst to zero */
#ifndef OVERRIDE_RNN_CLEAR
#define RNN_CLEAR(dst, n) (memset((dst), 0, (n)*sizeof(*(dst))))
#endif



#endif
