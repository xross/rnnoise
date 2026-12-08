RNNoise fork change log
======================

This records the changes made in this fork since upstream RNNoise ``v0.1.1``.
The tag identifies a source revision for consuming libraries.

v0.1.1+xmos.1
-------------

* Added opt-in single-precision frame processing, bounded stack allocation,
  and a 480-point real-input FFT path.
* Added opt-in precomputed tables and caller-allocated state, removing
  runtime FFT setup and heap allocation from the embedded configuration.
* Added an opt-in lower-memory path that reuses transform buffers and removes
  redundant state.
* Added hooks for replacing the pitch correlations and made the network
  activation functions available to alternate implementations.
* Added host regression tests for the default build and the new options.

The fork's build options are off by default. See ``README`` for their
dependencies and expected numerical differences.
