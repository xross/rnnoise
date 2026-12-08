/* Copyright (c) 2026 XMOS Ltd.
   Compares two outputs of run_frames: see test_options.sh. */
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

/* usage: compare <reference> <test> <min dB|exact> [<samples>]

   Prints whether the two raw float files are identical, or the ratio of the
   reference to the difference in dB. A minimum of "exact" requires them to
   be identical. With a number of samples, only that many from the start
   are compared. Returns 0 if the requirement is met. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
   FILE *fa, *fb;
   double sig = 0, err = 0, snr;
   long count = 0, differ = 0, limit = -1;
   float a, b;
   int exact;
   if (argc != 4 && argc != 5)
   {
      fprintf(stderr, "usage: %s <reference> <test> <min dB|exact> [<samples>]\n", argv[0]);
      return 2;
   }
   if (argc == 5) limit = atol(argv[4]);
   fa = fopen(argv[1], "rb");
   fb = fopen(argv[2], "rb");
   if (fa == NULL || fb == NULL)
   {
      fprintf(stderr, "cannot open the files\n");
      return 2;
   }
   exact = strcmp(argv[3], "exact") == 0;
   for (;;)
   {
      size_t na = fread(&a, sizeof(a), 1, fa);
      size_t nb = fread(&b, sizeof(b), 1, fb);
      if (na != nb)
      {
         printf("lengths differ\n");
         return 1;
      }
      if (na == 0 || count == limit) break;
      if (!(a == b)) differ++;
      sig += (double)a*a;
      err += ((double)a-b)*((double)a-b);
      count++;
   }
   if (count == 0 || !(sig > 0))
   {
      printf("no signal\n");
      return 1;
   }
   if (differ == 0)
   {
      printf("identical\n");
      return 0;
   }
   snr = 10*log10(sig/err);
   printf("%.1f dB (%ld of %ld samples differ)\n", snr, differ, count);
   if (exact) return 1;
   return snr >= atof(argv[3]) ? 0 : 1;
}
