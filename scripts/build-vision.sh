#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
swiftc -O -parse-as-library -module-cache-path "$PWD/build/modules" native/DisplayFeed.swift -o build/display-feed
build/display-feed --probe
