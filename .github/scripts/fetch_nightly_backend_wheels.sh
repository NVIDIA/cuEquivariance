#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Download the nightly wheels of the CUDA backend into a folder.
#
# The wheels are kept in a private container image that holds one folder, /wheels. The image
# is read with crane, so docker is not needed, and the registry login is deleted when the
# script ends.
#
#   NIGHTLY_WHEELS_USER    account that can read the image
#   NIGHTLY_WHEELS_TOKEN   token of that account
#
# usage: fetch_nightly_backend_wheels.sh <output folder>
set -euo pipefail

IMAGE=ghcr.io/nvidia/cuequivariance-ops-nightly:nightly
CRANE_VERSION=0.20.2
CRANE_SHA256=c14340087103ba9dadf61d45acd20675490fd0ccbd56ac7901fc1b502137f44b   # Linux_x86_64

: "${NIGHTLY_WHEELS_USER:?}" "${NIGHTLY_WHEELS_TOKEN:?}"
out=${1:?usage: $0 <output folder>}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export DOCKER_CONFIG=$work

curl -fsSL -o "$work/crane.tar.gz" \
    "https://github.com/google/go-containerregistry/releases/download/v${CRANE_VERSION}/go-containerregistry_Linux_x86_64.tar.gz"
echo "$CRANE_SHA256  $work/crane.tar.gz" | sha256sum -c -
tar -xzf "$work/crane.tar.gz" -C "$work" crane

printf '%s' "$NIGHTLY_WHEELS_TOKEN" \
    | "$work/crane" auth login "${IMAGE%%/*}" -u "$NIGHTLY_WHEELS_USER" --password-stdin
# The tag moves every night: resolve it once, then download and report that same image.
image=${IMAGE%:*}@$("$work/crane" digest "$IMAGE")
mkdir -p "$out"
"$work/crane" export "$image" - | tar -x -C "$out" --strip-components=1 wheels

echo "Nightly backend wheels, image $image:"
ls "$out"
