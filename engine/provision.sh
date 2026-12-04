#!/bin/bash
set -euo pipefail

revision=cb88bfffc43c2e322ad65b2fb56bcb6d1d38814d
checksum=043f6b8b93dd2500a2830e3447b5818a1f92c9f2319f51bb9d929e2d163f5b99
base=/opt/fvb
version="$base/festvox-$revision"
install -d "$base" "$base/est/bin" "$base/festival/bin" /var/lib/fvb
fresh_install=false
if [[ ${1:-} == --install-packages ]]; then
    shift
    fresh_install=true
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y --no-install-recommends festival speech-tools libestools-dev espeak-ng python3 python3-numpy \
        perl tcsh sox libsox-fmt-all htsengine file make g++ ca-certificates curl tini ffmpeg sshfs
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

if [[ ! -x "$version/src/ehmm/bin/ehmm" || ! -x "$version/src/ehmm/bin/edec" ]]; then
    archive=${1:-$base/festvox.tar.gz}
    if [[ ! -f "$archive" ]]; then
        curl --fail --silent --show-error --location --retry 2 \
            "https://codeload.github.com/festvox/festvox/tar.gz/$revision" -o "$archive.part"
        mv "$archive.part" "$archive"
    fi
    printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check
    tar -xzf "$archive" -C "$base"
    ehmm="$version/src/ehmm"
    cd "$ehmm/src"
    mkdir -p ../bin
    cp -p ../scripts/* ../bin/
    for tool in FeatureExtraction ConvertFeatsFileToBinaryFormat; do
        g++ -O3 -std=gnu++11 "$tool.cc" -o "../bin/$tool.part"
        mv "../bin/$tool.part" "../bin/$tool"
    done
    for tool in ScaleBinaryFeats edec ehmm; do
        g++ -O3 -std=gnu++11 "$tool.cc" threading.cc -pthread -o "../bin/$tool.part"
        mv "../bin/$tool.part" "../bin/$tool"
    done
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
