/* Copyright (c) 2026 XMOS Ltd.
   The configuration of the test of the pitch correlation overrides: see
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

/* Replaces each correlation of the pitch search with a function of
   override.c, as a port would with ones for its target. */

#ifndef TEST_OVERRIDE_CONFIG_H
#define TEST_OVERRIDE_CONFIG_H

#define OVERRIDE_PITCH_XCORR

#define OVERRIDE_CELT_INNER_PROD
float test_inner_prod(const float *x, const float *y, int N);
#define celt_inner_prod(x, y, N) test_inner_prod(x, y, N)

#define OVERRIDE_DUAL_INNER_PROD
void test_dual_inner_prod(const float *x, const float *y01, const float *y02,
      int N, float *xy1, float *xy2);
#define dual_inner_prod(x, y01, y02, N, xy1, xy2) test_dual_inner_prod(x, y01, y02, N, xy1, xy2)

void test_pitch_prepare(const float *buf, int len);
#define RNN_PITCH_PREPARE(buf, len) test_pitch_prepare(buf, len)

#endif
