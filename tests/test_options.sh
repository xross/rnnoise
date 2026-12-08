#!/bin/sh
# Copyright (c) 2026 XMOS Ltd.
#
# Host test of the build options of this fork (see README).
#
# Builds RNNoise with each option, runs a fixed test signal through it and
# compares the output with that of the unmodified RNNoise 0.1.1 sources,
# which are taken from the tag v0.1.1 of this repository.
#
#   sh tests/test_options.sh
#
# An option which only changes how memory is used must give the output of
# the code it replaces. An option which changes the arithmetic must stay
# within the stated distance of it.

set -e
cd "$(dirname "$0")/.."

CC=${CC:-cc}
# No contraction of a multiply and an add into one operation, so that code
# which is written in two ways gives one result
CFLAGS=${CFLAGS:--O2 -ffp-contract=off}
B=tests/build
SRCS="denoise.c rnn.c rnn_data.c pitch.c kiss_fft.c celt_lpc.c"
# Sources which this fork adds
NEW="rnnoise_tables.c"
BASE=v0.1.1

rm -rf $B
mkdir -p $B/ref $B/bin
git archive $BASE src include | tar -x -C $B/ref
$CC $CFLAGS tests/compare.c -lm -o $B/compare

fail=0

# build <name> <source tree> <extra sources> <options...>
build() {
    name=$1; tree=$2; extra=$3; shift 3
    srcs=""
    for s in $SRCS $extra; do srcs="$srcs $tree/src/$s"; done
    $CC $CFLAGS -I$tree/include -I$tree/src "$@" $srcs tests/run_frames.c -lm -o $B/bin/$name
    $B/bin/$name $B/$name.f32
}

# The test signal has digital silence after 200 frames. RNNoise stops the
# network while its input is silent, and a change to the arithmetic can
# stop it a frame sooner or later. The two then differ for a second or so
# after the silence, with neither wrong. A comparison of arithmetic is of
# the frames before it.
BEFORE_SILENCE=96000

# check <reference> <name> <exact|min dB> [<samples>]
check() {
    printf "%-34s vs %-22s " "$2" "$1"
    if $B/compare $B/$1.f32 $B/$2.f32 $3 $4; then :; else
        echo "    FAILED: required $3"
        fail=1
    fi
}

build ref $B/ref ""

# With no options the code is that of the base release
build default . ""
check ref default exact

# Buffers of a fixed size and no recursion
build fixed_stack . "" -DRNNOISE_FIXED_STACK=1 -Wvla -Werror=vla
check default fixed_stack exact

# Transforms with an FFT of half the size: the same but for rounding
build real_fft . "" -DRNNOISE_REAL_FFT=1
check default real_fft 100

# Constant tables in place of those computed at the first call. They are
# identical where the maths library of the host which wrote them rounds as
# this one does.
build const_tables . "$NEW" -DRNNOISE_CONST_TABLES=1
check default const_tables 120
build real_fft_const_tables . "$NEW" -DRNNOISE_REAL_FFT=1 -DRNNOISE_CONST_TABLES=1
check real_fft real_fft_const_tables 120

# The tables in the repository are those which dump_rnnoise_tables.c writes
$CC $CFLAGS -Iinclude -Isrc src/dump_rnnoise_tables.c src/kiss_fft.c -lm -o $B/bin/dump_rnnoise_tables
(cd $B && bin/dump_rnnoise_tables)
printf "%-34s vs %-22s " "rnnoise_tables.c" "dump_rnnoise_tables"
if cmp -s $B/rnnoise_tables.c src/rnnoise_tables.c; then
    echo "identical"
else
    echo "differs (the maths library of this host rounds differently)"
fi

# No dynamic memory in the library
build static_alloc . "$NEW" -DRNNOISE_STATIC_ALLOC=1 -DRNNOISE_CONST_TABLES=1
check const_tables static_alloc exact
# The objects of the library must not refer to the heap
mkdir -p $B/obj_static
for s in $SRCS $NEW; do
    $CC $CFLAGS -Iinclude -Isrc -DRNNOISE_STATIC_ALLOC=1 -DRNNOISE_CONST_TABLES=1 -c src/$s -o $B/obj_static/$s.o
done
printf "%-34s    %-22s " "static_alloc" "use of the heap"
if nm -u $B/obj_static/*.o | grep -E "(^|[[:space:]])_?(malloc|calloc|realloc|free)$"; then
    echo "    FAILED: the library refers to the heap"
    fail=1
else
    echo "none"
fi

# Less memory for each frame, with the output of the code it replaces
build low_memory . "" -DRNNOISE_REAL_FFT=1 -DRNNOISE_LOW_MEMORY=1
check real_fft low_memory exact

# The correlations of the pitch search replaced, as a port would
build override . "" -DHAVE_CONFIG_H -Itests/override tests/override/override.c
check default override exact

# Arithmetic in single precision: close to the base release, not identical
build single . "" -DRNNOISE_SINGLE_PRECISION=1
check default single 60 $BEFORE_SILENCE

# All the options together, as an embedded target would use them
ALL="-DRNNOISE_SINGLE_PRECISION=1 -DRNNOISE_FIXED_STACK=1 -DRNNOISE_REAL_FFT=1"
build single_real_fft . "" -DRNNOISE_SINGLE_PRECISION=1 -DRNNOISE_REAL_FFT=1
ALL="$ALL -DRNNOISE_CONST_TABLES=1 -DRNNOISE_STATIC_ALLOC=1 -DRNNOISE_LOW_MEMORY=1"
build all . "$NEW" $ALL -Wvla -Werror=vla
check single_real_fft all exact
check default all 60 $BEFORE_SILENCE

if [ $fail -ne 0 ]; then
    echo "FAILED"
    exit 1
fi
echo "PASSED"
