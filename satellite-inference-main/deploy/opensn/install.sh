#!/bin/bash
set -euo pipefail
app=$(cd -P "$(dirname "$0")" && pwd -P)
root=$(cd "$app/../.." && pwd -P)
base="$root/runtime/opensn"
src="$root/third_party/opensn/daemon"
if [ -n "${1:-}" ]; then src=$(realpath "$1"); fi
mkdir -p "$base"/{bin,deps,cache,state}
cd "$base/deps"
if ! [ -x usr/lib/go-1.26/bin/go ] || ! [ -x usr/bin/etcd ]; then
  apt-get download golang-1.26-go golang-1.26-src etcd-server
  for pkg in *.deb; do dpkg-deb -x "$pkg" .; done
fi
python3 "$app/instance_spec.py" "$src"
export GOROOT="$base/deps/usr/lib/go-1.26" GOPATH="$base/cache/go" GOCACHE="$base/cache/build" CGO_ENABLED=0 GOTOOLCHAIN=local
cd "$src"
go="$GOROOT/bin/go"
# Honor an explicit proxy or Go setting. On networks blocking the default
# proxy, use a reachable mirror for the public, go.sum-pinned modules.
if [[ -z ${GOPROXY+x} && $("$go" env GOPROXY) == "https://proxy.golang.org,direct" ]]; then
  probe=/github.com/google/uuid/@v/v1.6.0.info
  reachable() { curl -fsSL --connect-timeout 3 --max-time 5 "$1$probe" >/dev/null 2>&1; }
  if ! reachable https://proxy.golang.org && reachable https://goproxy.cn; then
    export GOPROXY=https://goproxy.cn,direct
    echo "Using $GOPROXY for pinned OpenSN modules"
  fi
fi
"$go" build -mod=readonly -trimpath -p 4 -buildvcs=false -overlay "$base/overlay.json" -o "$base/bin/NodeDaemon" .
"$go" mod verify
