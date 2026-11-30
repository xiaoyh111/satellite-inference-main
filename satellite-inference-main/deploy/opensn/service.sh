#!/bin/bash
set -euo pipefail
app=$(cd -P "$(dirname "$0")" && pwd -P)
base=$(cd "$app/../.." && pwd -P)/runtime/opensn
if [ "${1:-start}" = keepalive ]; then
  state="$base/../state"
  mkdir -p "$state"
  exec 9>"$state/keepalive.lock"
  flock -n 9 || exit 0
  rm -f "$state/keepalive.stop"
  while [ ! -f "$state/keepalive.stop" ]; do sleep 5; done
  exit 0
fi
cd "$base/daemon"
if ! systemctl is-active --quiet opensn-satlab-etcd.service; then
  directory=$(mktemp -d "$base/etcd-run-XXXXXXXX")
  systemd-run --collect --unit=opensn-satlab-etcd "$base/deps/usr/bin/etcd" --name satlab \
    --data-dir "$directory" --listen-client-urls http://127.0.0.1:12379 --advertise-client-urls http://127.0.0.1:12379 \
    --listen-peer-urls http://127.0.0.1:12380 --initial-advertise-peer-urls http://127.0.0.1:12380 --initial-cluster satlab=http://127.0.0.1:12380
fi
for i in {1..40}; do if curl -fsS --noproxy '*' http://127.0.0.1:12379/health >/dev/null 2>&1; then break; fi; sleep .25; done
curl -fsS --noproxy '*' http://127.0.0.1:12379/health
if ! systemctl is-active --quiet opensn-satlab-daemon.service; then
  iface=$(ip -4 route show default | awk 'NR==1 {print $5}')
  systemd-run --collect --unit=opensn-satlab-daemon --working-directory="$base/daemon" \
    --setenv="INTERFACE=$iface" --setenv=ETCD_ADDR=127.0.0.1 "$base/bin/NodeDaemon"
fi
for i in {1..80}; do if curl -fsS --noproxy '*' http://127.0.0.1:18080/api/instance/ >/dev/null 2>&1; then exit 0; fi; sleep .25; done
journalctl -u opensn-satlab-daemon -n 25 --no-pager
exit 1
