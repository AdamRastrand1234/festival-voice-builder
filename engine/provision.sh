#!/bin/bash
set -euo pipefail

revision=cb88bfffc43c2e322ad65b2fb56bcb6d1d38814d
checksum=043f6b8b93dd2500a2830e3447b5818a1f92c9f2319f51bb9d929e2d163f5b99
base=/opt/fvb
version="$base/festvox-$revision"
install -d "$base" "$base/est/bin" "$base/festival/bin" /var/lib/fvb
fresh_install=false
if [[ ${1:-} == --speech-runtime-only ]]; then
    runtime_only=true
    shift
else
    runtime_only=false
fi
if [[ ${1:-} == --install-packages ]]; then
    shift
    fresh_install=true
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y --no-install-recommends festival speech-tools libestools-dev espeak-ng python3 python3-numpy \
        perl tcsh sox libsox-fmt-all htsengine file make g++ ca-certificates curl bzip2 tini ffmpeg sshfs
fi

speech_runtime="$base/speech-v1"
check_speech_runtime() {
    [[ -x "$speech_runtime/bin/python" && -x "$speech_runtime/bin/mfa" ]] &&
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$speech_runtime/bin/python" -c 'import pyworld, sklearn' &&
        PATH="$speech_runtime/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$speech_runtime/bin/mfa" version
}

if ! check_speech_runtime >/dev/null 2>&1; then
    mamba_version=2.9.0-0
    mamba_sha=8761c382127e6363bd9e0a2451aa3ef90d071a79133f736e2f759a3bf13040dd
    if [[ ! -x "$base/bin/micromamba" ]]; then
        if ! command -v bzip2 >/dev/null; then
            apt-get update -qq
            apt-get install -y --no-install-recommends bzip2
        fi
        curl --fail --silent --show-error --location --retry 2 --connect-timeout 15 \
            "https://conda.anaconda.org/conda-forge/linux-64/micromamba-$mamba_version.tar.bz2" \
            -o "$base/micromamba.tar.bz2"
        printf '%s  %s\n' "$mamba_sha" "$base/micromamba.tar.bz2" | sha256sum --check
        tar -xjf "$base/micromamba.tar.bz2" -C "$base" bin/micromamba
        rm -f -- "$base/micromamba.tar.bz2"
    fi
    export MAMBA_ROOT_PREFIX="$base/mamba"
    mamba_action=(create)
    if [[ -f "$speech_runtime/conda-meta/history" ]]; then
        mamba_action=(install --force-reinstall)
    fi
    "$base/bin/micromamba" "${mamba_action[@]}" --yes --no-rc --override-channels -c conda-forge \
        -p "$speech_runtime" python=3.12 montreal-forced-aligner=3.3.10 pyworld=0.3.5 scikit-learn=1.7.2 'setuptools<81'
    check_speech_runtime
    "$base/bin/micromamba" clean --yes --all
fi
touch "$speech_runtime/.ready"
if "$runtime_only"; then
    exit
fi
for tool in ch_wave ch_track pda pitchmark sigfilter sig2fv na_play make_wagon_desc wagon wagon_test ols wfst_build wfst_run; do
    if path=$(command -v "$tool"); then
        ln -sfn "$path" "$base/est/bin/$tool"
    fi
done
ln -sfn /usr/bin/festival "$base/festival/bin/festival"
ln -sfn /usr/bin/text2wave "$base/festival/bin/text2wave"
examples="$base/distribution/usr/share/doc/festival/examples"
if [[ ! -x "$examples/dumpfeats" ]]; then
    install -d "$base/distribution"
    cd "$base/distribution"
    apt-get download "festival=$(dpkg-query -W -f='${Version}' festival)"
    archives=(festival_*.deb)
    dpkg-deb --fsys-tarfile "${archives[0]}" | tar -x ./usr/share/doc/festival/examples
fi
ln -sfn "$examples" "$base/festival/examples"

if [[ ! -f "$version/src/clustergen/setup_cg" ]]; then
    archive=${1:-$base/festvox.tar.gz}
    if [[ ! -f "$archive" ]]; then
        curl --fail --silent --show-error --location --retry 2 \
            "https://codeload.github.com/festvox/festvox/tar.gz/$revision" -o "$archive.part"
        mv "$archive.part" "$archive"
    fi
    printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check
    tar -xzf "$archive" -C "$base"
fi
ln -sfn "$version" "$base/festvox"

if [[ ! -x "$version/src/general/smooth_f0" ]]; then
    g++ -O3 -std=gnu++11 -I/usr/include/speech_tools "$version/src/general/smooth_f0_main.cc" \
        -lestools -lestbase -leststring -o "$version/src/general/smooth_f0.part"
    mv "$version/src/general/smooth_f0.part" "$version/src/general/smooth_f0"
fi

vc="$version/src/vc/src"
if [[ ! -x "$vc/analysis/analysis" || ! -x "$vc/mlpg/delta" || ! -f "$base/analysis-22050-v1" ]]; then
    # Festival Voice Builder uses one 22,050 Hz analysis and synthesis domain.
    sed -i 's/^#define ALPHA 0\.42$/#define ALPHA 0.455 \/\* Festival Voice Builder: 22050 Hz \*\//' \
        "$vc/analysis/analysis_sub.h"
    install -d "$base/analysis-build"
    cd "$base/analysis-build"
    objects=()
    for source in "$vc"/sp/*.cc "$vc"/sub/*.cc; do
        object="${source##*/}.o"
        if [[ ! -s "$object" ]]; then
            g++ -O3 -std=gnu++11 -c "$source" -o "$object.part"
            mv "$object.part" "$object"
        fi
        objects+=("$object")
    done
    g++ -O3 -std=gnu++11 "$vc/analysis/main.cc" "$vc/analysis/analysis_sub.cc" \
        "${objects[@]}" -o "$vc/analysis/analysis.part"
    g++ -O3 -std=gnu++11 "$vc/mlpg/main_dlt.cc" "$vc/mlpg/mlpg_sub.cc" \
        "${objects[@]}" -o "$vc/mlpg/delta.part"
    mv "$vc/analysis/analysis.part" "$vc/analysis/analysis"
    mv "$vc/mlpg/delta.part" "$vc/mlpg/delta"
    touch "$base/analysis-22050-v1"
fi
if "$fresh_install"; then
    cd "$base"
    apt-get clean
    find /var/lib/apt/lists -maxdepth 1 -type f -delete
    find "$base/distribution" -maxdepth 1 -type f -name 'festival_*.deb' -delete
    find "$base/analysis-build" -maxdepth 1 -type f -name '*.o' -delete
    rm -f -- "$base/festvox.tar.gz"
fi
festival --version
espeak-ng --version
