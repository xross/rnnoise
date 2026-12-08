/* Copyright (c) 2018 Gregor Richards
 * Copyright (c) 2017 Mozilla */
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

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "kiss_fft.h"
#include "common.h"
#include <math.h>
#include "rnnoise.h"
#include "pitch.h"
#include "arch.h"
#include "rnn.h"
#include "rnn_data.h"
#include "denoise.h"

#ifndef TRAINING
#define TRAINING 0
#endif

#if TRAINING && RNNOISE_LOW_MEMORY
#error "The training code does not build with RNNOISE_LOW_MEMORY"
#endif


/* The built-in model, used if no file is given as input */
extern const struct RNNModel rnnoise_model_orig;


static const opus_int16 eband5ms[] = {
/*0  200 400 600 800  1k 1.2 1.4 1.6  2k 2.4 2.8 3.2  4k 4.8 5.6 6.8  8k 9.6 12k 15.6 20k*/
  0,  1,  2,  3,  4,  5,  6,  7,  8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100
};


#if RNNOISE_CONST_TABLES

/* The tables are those of rnnoise_tables.c and there is nothing to set up */
#define RNN_KFFT (&rnn_kfft)
#define RNN_KFFT_HALF (&rnn_kfft_half)
#define RNN_HALF_WINDOW rnn_half_window
#define RNN_DCT_TABLE rnn_dct_table
/* The position of bin j of band i within the band */
#define BAND_FRAC(i, j, band_size) rnn_band_frac[(eband5ms[i]<<FRAME_SIZE_SHIFT) + (j)]
#define check_init()

#else

typedef struct {
  int init;
  kiss_fft_state *kfft;
#if RNNOISE_REAL_FFT
  kiss_fft_state *kfft_half;
#endif
  float half_window[FRAME_SIZE];
  float dct_table[NB_BANDS*NB_BANDS];
} CommonState;

#define RNN_KFFT common.kfft
#define RNN_KFFT_HALF common.kfft_half
#define RNN_HALF_WINDOW common.half_window
#define RNN_DCT_TABLE common.dct_table
#define BAND_FRAC(i, j, band_size) ((float)(j)/(band_size))

#endif /* RNNOISE_CONST_TABLES */

static void compute_band_energy(float *bandE, const kiss_fft_cpx *X) {
  int i;
  float sum[NB_BANDS] = {0};
  for (i=0;i<NB_BANDS-1;i++)
  {
    int j;
    int band_size;
    band_size = (eband5ms[i+1]-eband5ms[i])<<FRAME_SIZE_SHIFT;
    for (j=0;j<band_size;j++) {
      float tmp;
      float frac = BAND_FRAC(i, j, band_size);
      tmp = SQUARE(X[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].r);
      tmp += SQUARE(X[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].i);
      sum[i] += (1-frac)*tmp;
      sum[i+1] += frac*tmp;
    }
  }
  sum[0] *= 2;
  sum[NB_BANDS-1] *= 2;
  for (i=0;i<NB_BANDS;i++)
  {
    bandE[i] = sum[i];
  }
}

static void compute_band_corr(float *bandE, const kiss_fft_cpx *X, const kiss_fft_cpx *P) {
  int i;
  float sum[NB_BANDS] = {0};
  for (i=0;i<NB_BANDS-1;i++)
  {
    int j;
    int band_size;
    band_size = (eband5ms[i+1]-eband5ms[i])<<FRAME_SIZE_SHIFT;
    for (j=0;j<band_size;j++) {
      float tmp;
      float frac = BAND_FRAC(i, j, band_size);
      tmp = X[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].r * P[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].r;
      tmp += X[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].i * P[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].i;
      sum[i] += (1-frac)*tmp;
      sum[i+1] += frac*tmp;
    }
  }
  sum[0] *= 2;
  sum[NB_BANDS-1] *= 2;
  for (i=0;i<NB_BANDS;i++)
  {
    bandE[i] = sum[i];
  }
}

#if RNNOISE_LOW_MEMORY

/* The gains which interp_band_gain() gives, applied without an array of
   them. A bin above the last band has no gain from interp_band_gain(),
   which leaves what its caller put there: that is zero each time. */

/* X scaled by the gains */
static void band_gain_scale(kiss_fft_cpx *X, const float *bandE) {
  int i;
  for (i=0;i<NB_BANDS-1;i++)
  {
    int j;
    int band_size;
    band_size = (eband5ms[i+1]-eband5ms[i])<<FRAME_SIZE_SHIFT;
    for (j=0;j<band_size;j++) {
      float frac = BAND_FRAC(i, j, band_size);
      float gain;
      gain = (1-frac)*bandE[i] + frac*bandE[i+1];
      X[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].r *= gain;
      X[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].i *= gain;
    }
  }
  for (i=eband5ms[NB_BANDS-1]<<FRAME_SIZE_SHIFT;i<FREQ_SIZE;i++) {
    X[i].r *= 0;
    X[i].i *= 0;
  }
}

/* P with the gains, added to X */
static void band_gain_add(kiss_fft_cpx *X, const kiss_fft_cpx *P, const float *bandE) {
  int i;
  for (i=0;i<NB_BANDS-1;i++)
  {
    int j;
    int band_size;
    band_size = (eband5ms[i+1]-eband5ms[i])<<FRAME_SIZE_SHIFT;
    for (j=0;j<band_size;j++) {
      float frac = BAND_FRAC(i, j, band_size);
      float gain;
      gain = (1-frac)*bandE[i] + frac*bandE[i+1];
      X[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].r += gain*P[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].r;
      X[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].i += gain*P[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j].i;
    }
  }
}

#else

static void interp_band_gain(float *g, const float *bandE) {
  int i;
  memset(g, 0, FREQ_SIZE);
  for (i=0;i<NB_BANDS-1;i++)
  {
    int j;
    int band_size;
    band_size = (eband5ms[i+1]-eband5ms[i])<<FRAME_SIZE_SHIFT;
    for (j=0;j<band_size;j++) {
      float frac = BAND_FRAC(i, j, band_size);
      g[(eband5ms[i]<<FRAME_SIZE_SHIFT) + j] = (1-frac)*bandE[i] + frac*bandE[i+1];
    }
  }
}

#endif /* RNNOISE_LOW_MEMORY */


#if !RNNOISE_CONST_TABLES

CommonState common;

static void check_init() {
  int i;
  if (common.init) return;
  common.kfft = rnn_fft_alloc_twiddles(2*FRAME_SIZE, NULL, NULL, NULL, 0);
#if RNNOISE_REAL_FFT
  /* An FFT of half the size, which shares the twiddles */
  common.kfft_half = rnn_fft_alloc_twiddles(FRAME_SIZE, NULL, NULL, common.kfft, 0);
#endif
  for (i=0;i<FRAME_SIZE;i++)
    common.half_window[i] = sin(.5*M_PI*sin(.5*M_PI*(i+.5)/FRAME_SIZE) * sin(.5*M_PI*(i+.5)/FRAME_SIZE));
  for (i=0;i<NB_BANDS;i++) {
    int j;
    for (j=0;j<NB_BANDS;j++) {
      common.dct_table[i*NB_BANDS + j] = cos((i+.5)*j*M_PI/NB_BANDS);
      if (j==0) common.dct_table[i*NB_BANDS + j] *= sqrt(.5);
    }
  }
  common.init = 1;
}

#endif /* !RNNOISE_CONST_TABLES */

static void dct(float *out, const float *in) {
  int i;
  check_init();
  for (i=0;i<NB_BANDS;i++) {
    int j;
    float sum = 0;
    for (j=0;j<NB_BANDS;j++) {
      sum += in[j] * RNN_DCT_TABLE[j*NB_BANDS + i];
    }
    out[i] = sum*rnn_sqrt(RNN_FLT(2.)/22);
  }
}

#if 0
static void idct(float *out, const float *in) {
  int i;
  check_init();
  for (i=0;i<NB_BANDS;i++) {
    int j;
    float sum = 0;
    for (j=0;j<NB_BANDS;j++) {
      sum += in[j] * RNN_DCT_TABLE[i*NB_BANDS + j];
    }
    out[i] = sum*sqrt(2./22);
  }
}
#endif

#if RNNOISE_REAL_FFT

/* The signals transformed are real, of N = WINDOW_SIZE samples, and only
   the first N/2+1 bins of a spectrum are used. Each transform is done with
   a complex FFT of K = N/2 points on z[k] = x[2k] + j x[2k+1], whose
   spectrum is Z. With W = exp(-2 pi j/N), E the spectrum of the even
   samples and O that of the odd ones:

     E[k] = (Z[k] + conj(Z[K-k]))/2      O[k] = -j (Z[k] - conj(Z[K-k]))/2
     X[k] = E[k] + W^k O[k]

   The inverse takes the same steps in reverse, with X[k+K] = conj(X[K-k]):

     E[k] = X[k] + conj(X[K-k])          O[k] = (X[k] - conj(X[K-k])) conj(W^k)
     Z[k] = E[k] + j O[k]

   W^k for k < K are the first K twiddles of an FFT of N points, which the
   FFT of K points shares. */

/* Bin k of the spectrum, scaled as by rnn_fft(), from a = Z[k] and
   b = Z[K-k] */
static RNN_INLINE kiss_fft_cpx rfft_bin(kiss_fft_cpx a, kiss_fft_cpx b, kiss_twiddle_cpx w) {
  kiss_fft_cpx x;
  float er, ei, orr, oi;
  er = .5f*(a.r + b.r);
  ei = .5f*(a.i - b.i);
  orr = .5f*(a.i + b.i);
  oi = -.5f*(a.r - b.r);
  x.r = .5f*(er + orr*w.r - oi*w.i);
  x.i = .5f*(ei + orr*w.i + oi*w.r);
  return x;
}

/* Z[k] for the inverse, from a = X[k] and b = X[K-k] */
static RNN_INLINE kiss_fft_cpx rifft_bin(kiss_fft_cpx a, kiss_fft_cpx b, kiss_twiddle_cpx w) {
  kiss_fft_cpx z;
  float er, ei, dr, di, orr, oi;
  er = a.r + b.r;
  ei = a.i - b.i;
  dr = a.r - b.r;
  di = a.i + b.i;
  orr = dr*w.r + di*w.i;
  oi = di*w.r - dr*w.i;
  z.r = er - oi;
  z.i = ei + orr;
  return z;
}

#if RNNOISE_LOW_MEMORY

/* The window applied to the WINDOW_SIZE samples at in and their transform,
   as apply_window() and forward_transform() give, with out as the only
   buffer */
static void windowed_forward_transform(kiss_fft_cpx *out, const float *in) {
  int k;
  const int K = FRAME_SIZE;
  const kiss_fft_state *kfft;
  const kiss_twiddle_cpx *tw;
  const opus_int16 *bitrev;
  float scale;
  kiss_fft_cpx z0;
  check_init();
  kfft = RNN_KFFT_HALF;
  tw = kfft->twiddles;
  bitrev = kfft->bitrev;
  scale = kfft->scale;
  /* Each pair of windowed samples goes to the place and has the scale
     which rnn_fft_c() would give it */
  for (k=0;k<K/2;k++) {
    float re, im;
    re = in[2*k]*RNN_HALF_WINDOW[2*k];
    im = in[2*k+1]*RNN_HALF_WINDOW[2*k+1];
    out[bitrev[k]].r = scale*re;
    out[bitrev[k]].i = scale*im;
  }
  for (;k<K;k++) {
    float re, im;
    re = in[2*k]*RNN_HALF_WINDOW[WINDOW_SIZE-1-2*k];
    im = in[2*k+1]*RNN_HALF_WINDOW[WINDOW_SIZE-2-2*k];
    out[bitrev[k]].r = scale*re;
    out[bitrev[k]].i = scale*im;
  }
  rnn_fft_impl(kfft, out);
  /* Bins k and K-k of the spectrum are made from those two of the FFT, so
     each pair is replaced in turn */
  z0 = out[0];
  out[0].r = .5f*(z0.r + z0.i);
  out[0].i = 0;
  out[K].r = .5f*(z0.r - z0.i);
  out[K].i = 0;
  for (k=1;k<K/2;k++) {
    kiss_fft_cpx a = out[k];
    kiss_fft_cpx b = out[K-k];
    out[k] = rfft_bin(a, b, tw[k]);
    out[K-k] = rfft_bin(b, a, tw[K-k]);
  }
  out[K/2] = rfft_bin(out[K/2], out[K/2], tw[K/2]);
}

#else

static void forward_transform(kiss_fft_cpx *out, const float *in) {
  int k;
  const int K = FRAME_SIZE;
  const kiss_twiddle_cpx *tw;
  kiss_fft_cpx z[FRAME_SIZE];
  kiss_fft_cpx Z[FRAME_SIZE];
  check_init();
  tw = RNN_KFFT_HALF->twiddles;
  for (k=0;k<K;k++) {
    z[k].r = in[2*k];
    z[k].i = in[2*k+1];
  }
  rnn_fft(RNN_KFFT_HALF, z, Z, 0);
  out[0].r = .5f*(Z[0].r + Z[0].i);
  out[0].i = 0;
  out[K].r = .5f*(Z[0].r - Z[0].i);
  out[K].i = 0;
  for (k=1;k<K;k++) {
    out[k] = rfft_bin(Z[k], Z[K-k], tw[k]);
  }
}

static void inverse_transform(float *out, const kiss_fft_cpx *in) {
  int k;
  const int K = FRAME_SIZE;
  const kiss_twiddle_cpx *tw;
  kiss_fft_cpx Z[FRAME_SIZE];
  kiss_fft_cpx z[FRAME_SIZE];
  check_init();
  tw = RNN_KFFT_HALF->twiddles;
  for (k=0;k<K;k++) {
    Z[k] = rifft_bin(in[k], in[K-k], tw[k]);
  }
  rnn_ifft(RNN_KFFT_HALF, Z, z, 0);
  for (k=0;k<K;k++) {
    out[2*k] = z[k].r;
    out[2*k+1] = z[k].i;
  }
}

#endif /* RNNOISE_LOW_MEMORY */

#else

static void forward_transform(kiss_fft_cpx *out, const float *in) {
  int i;
  kiss_fft_cpx x[WINDOW_SIZE];
  kiss_fft_cpx y[WINDOW_SIZE];
  check_init();
  for (i=0;i<WINDOW_SIZE;i++) {
    x[i].r = in[i];
    x[i].i = 0;
  }
  rnn_fft(RNN_KFFT, x, y, 0);
  for (i=0;i<FREQ_SIZE;i++) {
    out[i] = y[i];
  }
}

static void inverse_transform(float *out, const kiss_fft_cpx *in) {
  int i;
  kiss_fft_cpx x[WINDOW_SIZE];
  kiss_fft_cpx y[WINDOW_SIZE];
  check_init();
  for (i=0;i<FREQ_SIZE;i++) {
    x[i] = in[i];
  }
  for (;i<WINDOW_SIZE;i++) {
    x[i].r = x[WINDOW_SIZE - i].r;
    x[i].i = -x[WINDOW_SIZE - i].i;
  }
  rnn_fft(RNN_KFFT, x, y, 0);
  /* output in reverse order for IFFT. */
  out[0] = WINDOW_SIZE*y[0].r;
  for (i=1;i<WINDOW_SIZE;i++) {
    out[i] = WINDOW_SIZE*y[WINDOW_SIZE - i].r;
  }
}

#endif /* RNNOISE_REAL_FFT */

#if !RNNOISE_LOW_MEMORY
static void apply_window(float *x) {
  int i;
  check_init();
  for (i=0;i<FRAME_SIZE;i++) {
    x[i] *= RNN_HALF_WINDOW[i];
    x[WINDOW_SIZE - 1 - i] *= RNN_HALF_WINDOW[i];
  }
}
#endif

int rnnoise_get_size() {
  return sizeof(DenoiseState);
}

int rnnoise_get_frame_size() {
  return FRAME_SIZE;
}

int rnnoise_init(DenoiseState *st, RNNModel *model) {
  memset(st, 0, sizeof(*st));
  if (model)
    st->rnn.model = model;
  else
    st->rnn.model = &rnnoise_model_orig;
#if RNNOISE_STATIC_ALLOC
  /* The states of the GRUs are within st, and are now clear */
  if (st->rnn.model->vad_gru_size > RNN_VAD_GRU_STATE_SIZE
      || st->rnn.model->noise_gru_size > RNN_NOISE_GRU_STATE_SIZE
      || st->rnn.model->denoise_gru_size > RNN_DENOISE_GRU_STATE_SIZE)
    return -1;
#else
  st->rnn.vad_gru_state = calloc(sizeof(float), st->rnn.model->vad_gru_size);
  st->rnn.noise_gru_state = calloc(sizeof(float), st->rnn.model->noise_gru_size);
  st->rnn.denoise_gru_state = calloc(sizeof(float), st->rnn.model->denoise_gru_size);
#endif
  return 0;
}

#if !RNNOISE_STATIC_ALLOC

DenoiseState *rnnoise_create(RNNModel *model) {
  DenoiseState *st;
  st = malloc(rnnoise_get_size());
  rnnoise_init(st, model);
  return st;
}

void rnnoise_destroy(DenoiseState *st) {
  free(st->rnn.vad_gru_state);
  free(st->rnn.noise_gru_state);
  free(st->rnn.denoise_gru_state);
  free(st);
}

#endif /* !RNNOISE_STATIC_ALLOC */

#if TRAINING
int lowpass = FREQ_SIZE;
int band_lp = NB_BANDS;
#endif

#if !RNNOISE_LOW_MEMORY
static void frame_analysis(DenoiseState *st, kiss_fft_cpx *X, float *Ex, const float *in) {
  int i;
  float x[WINDOW_SIZE];
  RNN_COPY(x, st->analysis_mem, FRAME_SIZE);
  for (i=0;i<FRAME_SIZE;i++) x[FRAME_SIZE + i] = in[i];
  RNN_COPY(st->analysis_mem, in, FRAME_SIZE);
  apply_window(x);
  forward_transform(X, x);
#if TRAINING
  for (i=lowpass;i<FREQ_SIZE;i++)
    X[i].r = X[i].i = 0;
#endif
  compute_band_energy(Ex, X);
}
#endif

static int compute_frame_features(DenoiseState *st, kiss_fft_cpx *X, kiss_fft_cpx *P,
                                  float *Ex, float *Ep, float *Exp, float *features, const float *in) {
  int i;
  float E = 0;
  float *ceps_0, *ceps_1, *ceps_2;
  float spec_variability = 0;
  float Ly[NB_BANDS];
#if !RNNOISE_LOW_MEMORY
  float p[WINDOW_SIZE];
#endif
  float pitch_buf[PITCH_BUF_SIZE>>1];
  int pitch_index;
  float gain;
  float *(pre[1]);
  float tmp[NB_BANDS];
  float follow, logMax;
#if RNNOISE_LOW_MEMORY
  /* The caller has put the frame at the end of st->pitch_buf. The frame
     before it, which frame_analysis() keeps in analysis_mem, is there too. */
  (void)in;
  windowed_forward_transform(X, &st->pitch_buf[PITCH_BUF_SIZE-WINDOW_SIZE]);
  compute_band_energy(Ex, X);
#else
  frame_analysis(st, X, Ex, in);
  RNN_MOVE(st->pitch_buf, &st->pitch_buf[FRAME_SIZE], PITCH_BUF_SIZE-FRAME_SIZE);
  RNN_COPY(&st->pitch_buf[PITCH_BUF_SIZE-FRAME_SIZE], in, FRAME_SIZE);
#endif
  pre[0] = &st->pitch_buf[0];
  rnn_pitch_downsample(pre, pitch_buf, PITCH_BUF_SIZE, 1);
  RNN_PITCH_PREPARE(pitch_buf, PITCH_BUF_SIZE>>1);
  rnn_pitch_search(pitch_buf+(PITCH_MAX_PERIOD>>1), pitch_buf, PITCH_FRAME_SIZE,
               PITCH_MAX_PERIOD-3*PITCH_MIN_PERIOD, &pitch_index);
  pitch_index = PITCH_MAX_PERIOD-pitch_index;

  gain = rnn_remove_doubling(pitch_buf, PITCH_MAX_PERIOD, PITCH_MIN_PERIOD,
          PITCH_FRAME_SIZE, &pitch_index, st->last_period, st->last_gain);
  st->last_period = pitch_index;
  st->last_gain = gain;
#if RNNOISE_LOW_MEMORY
  windowed_forward_transform(P, &st->pitch_buf[PITCH_BUF_SIZE-WINDOW_SIZE-pitch_index]);
#else
  for (i=0;i<WINDOW_SIZE;i++)
    p[i] = st->pitch_buf[PITCH_BUF_SIZE-WINDOW_SIZE-pitch_index+i];
  apply_window(p);
  forward_transform(P, p);
#endif
  compute_band_energy(Ep, P);
  compute_band_corr(Exp, X, P);
  for (i=0;i<NB_BANDS;i++) Exp[i] = Exp[i]/rnn_sqrt(RNN_FLT(.001)+Ex[i]*Ep[i]);
  dct(tmp, Exp);
  for (i=0;i<NB_DELTA_CEPS;i++) features[NB_BANDS+2*NB_DELTA_CEPS+i] = tmp[i];
  features[NB_BANDS+2*NB_DELTA_CEPS] -= RNN_FLT(1.3);
  features[NB_BANDS+2*NB_DELTA_CEPS+1] -= RNN_FLT(0.9);
  features[NB_BANDS+3*NB_DELTA_CEPS] = RNN_FLT(.01)*(pitch_index-300);
  logMax = -2;
  follow = -2;
  for (i=0;i<NB_BANDS;i++) {
    Ly[i] = rnn_log10(RNN_FLT(1e-2)+Ex[i]);
    Ly[i] = MAX16(logMax-7, MAX16(follow-RNN_FLT(1.5), Ly[i]));
    logMax = MAX16(logMax, Ly[i]);
    follow = MAX16(follow-RNN_FLT(1.5), Ly[i]);
    E += Ex[i];
  }
  if (!TRAINING && E < RNN_FLT(0.04)) {
    /* If there's no audio, avoid messing up the state. */
    RNN_CLEAR(features, NB_FEATURES);
    return 1;
  }
  dct(features, Ly);
  features[0] -= 12;
  features[1] -= 4;
  ceps_0 = st->cepstral_mem[st->memid];
  ceps_1 = (st->memid < 1) ? st->cepstral_mem[CEPS_MEM+st->memid-1] : st->cepstral_mem[st->memid-1];
  ceps_2 = (st->memid < 2) ? st->cepstral_mem[CEPS_MEM+st->memid-2] : st->cepstral_mem[st->memid-2];
  for (i=0;i<NB_BANDS;i++) ceps_0[i] = features[i];
  st->memid++;
  for (i=0;i<NB_DELTA_CEPS;i++) {
    features[i] = ceps_0[i] + ceps_1[i] + ceps_2[i];
    features[NB_BANDS+i] = ceps_0[i] - ceps_2[i];
    features[NB_BANDS+NB_DELTA_CEPS+i] =  ceps_0[i] - 2*ceps_1[i] + ceps_2[i];
  }
  /* Spectral variability features. */
  if (st->memid == CEPS_MEM) st->memid = 0;
  for (i=0;i<CEPS_MEM;i++)
  {
    int j;
    float mindist = 1e15f;
    for (j=0;j<CEPS_MEM;j++)
    {
      int k;
      float dist=0;
      for (k=0;k<NB_BANDS;k++)
      {
        float tmp;
        tmp = st->cepstral_mem[i][k] - st->cepstral_mem[j][k];
        dist += tmp*tmp;
      }
      if (j!=i)
        mindist = MIN32(mindist, dist);
    }
    spec_variability += mindist;
  }
  features[NB_BANDS+3*NB_DELTA_CEPS+1] = spec_variability/CEPS_MEM-RNN_FLT(2.1);
  return TRAINING && E < 0.1;
}

#if RNNOISE_LOW_MEMORY
/* The inverse transform, the window and the overlap, with work as the only
   buffer: FRAME_SIZE elements, which may not be y */
static void frame_synthesis(DenoiseState *st, float *out, const kiss_fft_cpx *y, kiss_fft_cpx *work) {
  int k;
  const int K = FRAME_SIZE;
  const kiss_fft_state *kfft;
  const kiss_twiddle_cpx *tw;
  const opus_int16 *bitrev;
  check_init();
  kfft = RNN_KFFT_HALF;
  tw = kfft->twiddles;
  bitrev = kfft->bitrev;
  /* As rnn_ifft_c(): the conjugate of each element goes to its place for
     the FFT, and the result is the conjugate of what comes out */
  for (k=0;k<K;k++) {
    kiss_fft_cpx z = rifft_bin(y[k], y[K-k], tw[k]);
    work[bitrev[k]].r = z.r;
    work[bitrev[k]].i = -z.i;
  }
  rnn_fft_impl(kfft, work);
  /* Samples 2k and 2k+1 are the real part of work[k] and its imaginary
     part negated. The first half of them is the output, with what was
     kept of the last frame. The second half is kept for the next. */
  for (k=0;k<K/2;k++) {
    float x0, x1;
    x0 = work[k].r*RNN_HALF_WINDOW[2*k];
    x1 = -work[k].i*RNN_HALF_WINDOW[2*k+1];
    out[2*k] = x0 + st->synthesis_mem[2*k];
    out[2*k+1] = x1 + st->synthesis_mem[2*k+1];
  }
  for (;k<K;k++) {
    st->synthesis_mem[2*k-K] = work[k].r*RNN_HALF_WINDOW[WINDOW_SIZE-1-2*k];
    st->synthesis_mem[2*k+1-K] = -work[k].i*RNN_HALF_WINDOW[WINDOW_SIZE-2-2*k];
  }
}
#else
static void frame_synthesis(DenoiseState *st, float *out, const kiss_fft_cpx *y) {
  float x[WINDOW_SIZE];
  int i;
  inverse_transform(x, y);
  apply_window(x);
  for (i=0;i<FRAME_SIZE;i++) out[i] = x[i] + st->synthesis_mem[i];
  RNN_COPY(st->synthesis_mem, &x[FRAME_SIZE], FRAME_SIZE);
}
#endif

static void biquad(float *y, float mem[2], const float *x, const float *b, const float *a, int N) {
  int i;
  for (i=0;i<N;i++) {
    float xi, yi;
    xi = x[i];
    yi = x[i] + mem[0];
#if RNNOISE_SINGLE_PRECISION
    mem[0] = mem[1] + (b[0]*xi - a[0]*yi);
    mem[1] = (b[1]*xi - a[1]*yi);
#else
    mem[0] = mem[1] + (b[0]*(double)xi - a[0]*(double)yi);
    mem[1] = (b[1]*(double)xi - a[1]*(double)yi);
#endif
    y[i] = yi;
  }
}

static void pitch_filter(kiss_fft_cpx *X, const kiss_fft_cpx *P, const float *Ex, const float *Ep,
                  const float *Exp, const float *g) {
  int i;
  float r[NB_BANDS];
#if !RNNOISE_LOW_MEMORY
  float rf[FREQ_SIZE] = {0};
#endif
  for (i=0;i<NB_BANDS;i++) {
#if 0
    if (Exp[i]>g[i]) r[i] = 1;
    else r[i] = Exp[i]*(1-g[i])/(.001 + g[i]*(1-Exp[i]));
    r[i] = MIN16(1, MAX16(0, r[i]));
#else
    if (Exp[i]>g[i]) r[i] = 1;
    else r[i] = SQUARE(Exp[i])*(1-SQUARE(g[i]))/(RNN_FLT(.001) + SQUARE(g[i])*(1-SQUARE(Exp[i])));
    r[i] = rnn_sqrt(MIN16(1, MAX16(0, r[i])));
#endif
    r[i] *= rnn_sqrt(Ex[i]/(RNN_FLT(1e-8)+Ep[i]));
  }
#if RNNOISE_LOW_MEMORY
  band_gain_add(X, P, r);
#else
  interp_band_gain(rf, r);
  for (i=0;i<FREQ_SIZE;i++) {
    X[i].r += rf[i]*P[i].r;
    X[i].i += rf[i]*P[i].i;
  }
#endif
  float newE[NB_BANDS];
  compute_band_energy(newE, X);
  float norm[NB_BANDS];
#if !RNNOISE_LOW_MEMORY
  float normf[FREQ_SIZE]={0};
#endif
  for (i=0;i<NB_BANDS;i++) {
    norm[i] = rnn_sqrt(Ex[i]/(RNN_FLT(1e-8)+newE[i]));
  }
#if RNNOISE_LOW_MEMORY
  band_gain_scale(X, norm);
#else
  interp_band_gain(normf, norm);
  for (i=0;i<FREQ_SIZE;i++) {
    X[i].r *= normf[i];
    X[i].i *= normf[i];
  }
#endif
}

float rnnoise_process_frame(DenoiseState *st, float *out, const float *in) {
  int i;
  kiss_fft_cpx X[FREQ_SIZE];
#if RNNOISE_LOW_MEMORY
  /* The spectrum of the pitch, and then the buffer of frame_synthesis() */
  kiss_fft_cpx P[FREQ_SIZE];
#else
  kiss_fft_cpx P[WINDOW_SIZE];
  float x[FRAME_SIZE];
#endif
  float Ex[NB_BANDS], Ep[NB_BANDS];
  float Exp[NB_BANDS];
  float features[NB_FEATURES];
  float g[NB_BANDS];
#if !RNNOISE_LOW_MEMORY
  float gf[FREQ_SIZE]={1};
#endif
  float vad_prob = 0;
  int silence;
  static const float a_hp[2] = {-1.99599, 0.99600};
  static const float b_hp[2] = {-2, 1};
#if RNNOISE_LOW_MEMORY
  /* The filtered frame goes straight to the end of the pitch buffer */
  RNN_MOVE(st->pitch_buf, &st->pitch_buf[FRAME_SIZE], PITCH_BUF_SIZE-FRAME_SIZE);
  biquad(&st->pitch_buf[PITCH_BUF_SIZE-FRAME_SIZE], st->mem_hp_x, in, b_hp, a_hp, FRAME_SIZE);
  silence = compute_frame_features(st, X, P, Ex, Ep, Exp, features, NULL);
#else
  biquad(x, st->mem_hp_x, in, b_hp, a_hp, FRAME_SIZE);
  silence = compute_frame_features(st, X, P, Ex, Ep, Exp, features, x);
#endif

  if (!silence) {
    compute_rnn(&st->rnn, g, &vad_prob, features);
    pitch_filter(X, P, Ex, Ep, Exp, g);
    for (i=0;i<NB_BANDS;i++) {
      float alpha = .6f;
      g[i] = MAX16(g[i], alpha*st->lastg[i]);
      st->lastg[i] = g[i];
    }
#if RNNOISE_LOW_MEMORY
    band_gain_scale(X, g);
#else
    interp_band_gain(gf, g);
#if 1
    for (i=0;i<FREQ_SIZE;i++) {
      X[i].r *= gf[i];
      X[i].i *= gf[i];
    }
#endif
#endif
  }

#if RNNOISE_LOW_MEMORY
  frame_synthesis(st, out, X, P);
#else
  frame_synthesis(st, out, X);
#endif
  return vad_prob;
}

#if TRAINING

static float uni_rand() {
  return rand()/(double)RAND_MAX-.5;
}

static void rand_resp(float *a, float *b) {
  a[0] = .75*uni_rand();
  a[1] = .75*uni_rand();
  b[0] = .75*uni_rand();
  b[1] = .75*uni_rand();
}

int main(int argc, char **argv) {
  int i;
  int count=0;
  static const float a_hp[2] = {-1.99599, 0.99600};
  static const float b_hp[2] = {-2, 1};
  float a_noise[2] = {0};
  float b_noise[2] = {0};
  float a_sig[2] = {0};
  float b_sig[2] = {0};
  float mem_hp_x[2]={0};
  float mem_hp_n[2]={0};
  float mem_resp_x[2]={0};
  float mem_resp_n[2]={0};
  float x[FRAME_SIZE];
  float n[FRAME_SIZE];
  float xn[FRAME_SIZE];
  int vad_cnt=0;
  int gain_change_count=0;
  float speech_gain = 1, noise_gain = 1;
  FILE *f1, *f2;
  int maxCount;
  DenoiseState *st;
  DenoiseState *noise_state;
  DenoiseState *noisy;
  st = rnnoise_create(NULL);
  noise_state = rnnoise_create(NULL);
  noisy = rnnoise_create(NULL);
  if (argc!=4) {
    fprintf(stderr, "usage: %s <speech> <noise> <count>\n", argv[0]);
    return 1;
  }
  f1 = fopen(argv[1], "r");
  f2 = fopen(argv[2], "r");
  maxCount = atoi(argv[3]);
  for(i=0;i<150;i++) {
    short tmp[FRAME_SIZE];
    fread(tmp, sizeof(short), FRAME_SIZE, f2);
  }
  while (1) {
    kiss_fft_cpx X[FREQ_SIZE], Y[FREQ_SIZE], N[FREQ_SIZE], P[WINDOW_SIZE];
    float Ex[NB_BANDS], Ey[NB_BANDS], En[NB_BANDS], Ep[NB_BANDS];
    float Exp[NB_BANDS];
    float Ln[NB_BANDS];
    float features[NB_FEATURES];
    float g[NB_BANDS];
    short tmp[FRAME_SIZE];
    float vad=0;
    float E=0;
    if (count==maxCount) break;
    if ((count%1000)==0) fprintf(stderr, "%d\r", count);
    if (++gain_change_count > 2821) {
      speech_gain = pow(10., (-40+(rand()%60))/20.);
      noise_gain = pow(10., (-30+(rand()%50))/20.);
      if (rand()%10==0) noise_gain = 0;
      noise_gain *= speech_gain;
      if (rand()%10==0) speech_gain = 0;
      gain_change_count = 0;
      rand_resp(a_noise, b_noise);
      rand_resp(a_sig, b_sig);
      lowpass = FREQ_SIZE * 3000./24000. * pow(50., rand()/(double)RAND_MAX);
      for (i=0;i<NB_BANDS;i++) {
        if (eband5ms[i]<<FRAME_SIZE_SHIFT > lowpass) {
          band_lp = i;
          break;
        }
      }
    }
    if (speech_gain != 0) {
      fread(tmp, sizeof(short), FRAME_SIZE, f1);
      if (feof(f1)) {
        rewind(f1);
        fread(tmp, sizeof(short), FRAME_SIZE, f1);
      }
      for (i=0;i<FRAME_SIZE;i++) x[i] = speech_gain*tmp[i];
      for (i=0;i<FRAME_SIZE;i++) E += tmp[i]*(float)tmp[i];
    } else {
      for (i=0;i<FRAME_SIZE;i++) x[i] = 0;
      E = 0;
    }
    if (noise_gain!=0) {
      fread(tmp, sizeof(short), FRAME_SIZE, f2);
      if (feof(f2)) {
        rewind(f2);
        fread(tmp, sizeof(short), FRAME_SIZE, f2);
      }
      for (i=0;i<FRAME_SIZE;i++) n[i] = noise_gain*tmp[i];
    } else {
      for (i=0;i<FRAME_SIZE;i++) n[i] = 0;
    }
    biquad(x, mem_hp_x, x, b_hp, a_hp, FRAME_SIZE);
    biquad(x, mem_resp_x, x, b_sig, a_sig, FRAME_SIZE);
    biquad(n, mem_hp_n, n, b_hp, a_hp, FRAME_SIZE);
    biquad(n, mem_resp_n, n, b_noise, a_noise, FRAME_SIZE);
    for (i=0;i<FRAME_SIZE;i++) xn[i] = x[i] + n[i];
    if (E > 1e9f) {
      vad_cnt=0;
    } else if (E > 1e8f) {
      vad_cnt -= 5;
    } else if (E > 1e7f) {
      vad_cnt++;
    } else {
      vad_cnt+=2;
    }
    if (vad_cnt < 0) vad_cnt = 0;
    if (vad_cnt > 15) vad_cnt = 15;

    if (vad_cnt >= 10) vad = 0;
    else if (vad_cnt > 0) vad = 0.5f;
    else vad = 1.f;

    frame_analysis(st, Y, Ey, x);
    frame_analysis(noise_state, N, En, n);
    for (i=0;i<NB_BANDS;i++) Ln[i] = log10(1e-2+En[i]);
    int silence = compute_frame_features(noisy, X, P, Ex, Ep, Exp, features, xn);
    pitch_filter(X, P, Ex, Ep, Exp, g);
    //printf("%f %d\n", noisy->last_gain, noisy->last_period);
    for (i=0;i<NB_BANDS;i++) {
      g[i] = sqrt((Ey[i]+1e-3)/(Ex[i]+1e-3));
      if (g[i] > 1) g[i] = 1;
      if (silence || i > band_lp) g[i] = -1;
      if (Ey[i] < 5e-2 && Ex[i] < 5e-2) g[i] = -1;
      if (vad==0 && noise_gain==0) g[i] = -1;
    }
    count++;
#if 1
    fwrite(features, sizeof(float), NB_FEATURES, stdout);
    fwrite(g, sizeof(float), NB_BANDS, stdout);
    fwrite(Ln, sizeof(float), NB_BANDS, stdout);
    fwrite(&vad, sizeof(float), 1, stdout);
#endif
  }
  fprintf(stderr, "matrix size: %d x %d\n", count, NB_FEATURES + 2*NB_BANDS + 1);
  fclose(f1);
  fclose(f2);
  return 0;
}

#endif
