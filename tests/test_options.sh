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

if [ $fail -ne 0 ]; then
    echo "FAILED"
    exit 1
fi
echo "PASSED"
