#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
./dive stop
./dive build
./dive start
