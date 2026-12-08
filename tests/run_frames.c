/* Copyright (c) 2026 XMOS Ltd.
   Test driver for the build options of this fork: see test_options.sh. */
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

/* Runs RNNoise over a fixed test signal and writes the output as raw
   float. The signal has voiced bursts of varying pitch in noise of varying
   level, a loud passage and digital silence, so that the pitch search, the
   pitch filter and the silence branch are all used. It needs no test data
   and is the same on every host.

   Only rnnoise_get_size(), rnnoise_init() and rnnoise_process_frame() are
   used, so the driver builds against any set of the options.

   With a second file name the test signal is written there too, for a
   port to run through its own build. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "rnnoise.h"

#define FRAME_SIZE 480
#define NB_FRAMES 500

static unsigned int seed = 22222;

static float noise(void)
{
   seed = seed*1664525u + 1013904223u;
   return (int)(seed>>16) - 32768;
}

int main(int argc, char **argv)
{
   int f, i;
   double phase = 0;
   float x[FRAME_SIZE];
   FILE *fout;
   FILE *fin = NULL;
   DenoiseState *st;
   if (argc != 2 && argc != 3)
   {
      fprintf(stderr, "usage: %s <output float file> [<input float file>]\n", argv[0]);
      return 1;
   }
   fout = fopen(argv[1], "wb");
   if (argc == 3) fin = fopen(argv[2], "wb");
   st = malloc(rnnoise_get_size());
   if (fout == NULL || st == NULL || rnnoise_init(st, NULL) != 0)
   {
      fprintf(stderr, "cannot start\n");
      return 1;
   }
   for (f=0;f<NB_FRAMES;f++)
   {
      /* Sections of 50 frames (0.5 s) */
      int section = f/50;
      float noise_gain = section%3 == 0 ? .01f : section%3 == 1 ? .05f : .2f;
      int voiced = (f/12)%2;
      double f0 = 95 + 23*((f/24)%9);
      float level = section == 6 ? 9000 : 2500;
      for (i=0;i<FRAME_SIZE;i++)
      {
         float v = 0;
         if (voiced)
         {
            phase += 2*3.14159265358979*f0/48000;
            if (phase > 2*3.14159265358979) phase -= 2*3.14159265358979;
            v = level*(sin(phase) + .5*sin(2*phase) + .3*sin(3*phase) + .2*sin(5*phase));
         }
         x[i] = v + noise_gain*noise();
         /* Digital silence, then a restart from it */
         if (section == 4) x[i] = 0;
         if (x[i] > 32767) x[i] = 32767;
         if (x[i] < -32768) x[i] = -32768;
      }
      if (fin != NULL) fwrite(x, sizeof(float), FRAME_SIZE, fin);
      rnnoise_process_frame(st, x, x);
      fwrite(x, sizeof(float), FRAME_SIZE, fout);
   }
   fclose(fout);
   if (fin != NULL) fclose(fin);
   free(st);
   return 0;
}
