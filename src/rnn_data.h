#ifndef RNN_DATA_H
#define RNN_DATA_H

#include "rnn.h"

struct RNNModel {
  int input_dense_size;
  const DenseLayer *input_dense;

  int vad_gru_size;
  const GRULayer *vad_gru;

  int noise_gru_size;
  const GRULayer *noise_gru;

  int denoise_gru_size;
  const GRULayer *denoise_gru;

  int denoise_output_size;
  const DenseLayer *denoise_output;

  int vad_output_size;
  const DenseLayer *vad_output;
};

#if RNNOISE_STATIC_ALLOC
/* The state of each GRU is within RNNState. These are the sizes of the
   built-in model: rnnoise_init() refuses a model which needs more. */
#ifndef RNN_VAD_GRU_STATE_SIZE
#define RNN_VAD_GRU_STATE_SIZE 24
#endif
#ifndef RNN_NOISE_GRU_STATE_SIZE
#define RNN_NOISE_GRU_STATE_SIZE 48
#endif
#ifndef RNN_DENOISE_GRU_STATE_SIZE
#define RNN_DENOISE_GRU_STATE_SIZE 96
#endif
#endif

struct RNNState {
  const RNNModel *model;
#if RNNOISE_STATIC_ALLOC
  float vad_gru_state[RNN_VAD_GRU_STATE_SIZE];
  float noise_gru_state[RNN_NOISE_GRU_STATE_SIZE];
  float denoise_gru_state[RNN_DENOISE_GRU_STATE_SIZE];
#else
  float *vad_gru_state;
  float *noise_gru_state;
  float *denoise_gru_state;
#endif
};


#endif
