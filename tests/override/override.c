/* Copyright (c) 2026 XMOS Ltd.
   The functions of the test of the pitch correlation overrides: see
   test_options.sh. */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/* Each function sums in the order of the one it replaces, so the output
   must be that of the build without them. They also check what pitch.h
   says of the buffer: that RNN_PITCH_PREPARE() is called for each frame,
   and that every correlation but the coarse one of rnn_pitch_xcorr() is
   within the buffer it was given. */

#include <stdio.h>
#include <stdlib.h>
#include "config.h"

static const float *buffer;
static int buffer_len;

static void within(const float *p, int N)
{
   if (buffer == NULL || p < buffer || p + N > buffer + buffer_len)
   {
      fprintf(stderr, "a correlation outside the prepared buffer\n");
      exit(1);
   }
}

void test_pitch_prepare(const float *buf, int len)
{
   buffer = buf;
   buffer_len = len;
}

float test_inner_prod(const float *x, const float *y, int N)
{
   int i;
   float xy = 0;
   within(x, N);
   within(y, N);
   for (i=0;i<N;i++)
      xy = xy + x[i]*y[i];
   return xy;
}

void test_dual_inner_prod(const float *x, const float *y01, const float *y02,
      int N, float *xy1, float *xy2)
{
   *xy1 = test_inner_prod(x, y01, N);
   *xy2 = test_inner_prod(x, y02, N);
}

void rnn_pitch_xcorr(const float *x, const float *y, float *xcorr, int len, int max_pitch)
{
   int i, j;
   for (i=0;i<max_pitch;i++)
   {
      float sum = 0;
      for (j=0;j<len;j++)
         sum = sum + x[j]*y[i+j];
      xcorr[i] = sum;
   }
}
