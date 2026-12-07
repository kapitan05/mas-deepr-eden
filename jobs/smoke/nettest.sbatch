#!/bin/bash
# Role via ROLE=server|client, TAG shared. TCP reachability stud-3 -> stud-2 on the NCCL/store ports.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 00:10:00
#SBATCH -J nettest
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
R=$HOME/mas-deepr-eden/runs/rdv/$TAG; mkdir -p $R
IP=$(ip -4 -o addr show eno16905np1 | awk '{print $4}' | cut -d/ -f1)
if [ "$ROLE" = server ]; then
  echo $IP > $R/ip; echo "server $(hostname) $IP"
  python3 - <<PY
import socket, threading, time
def srv(port, fam):
    s = socket.socket(fam); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0" if fam == socket.AF_INET else "::", port)); s.listen(5)
    print("listening", port, "ipv4" if fam == socket.AF_INET else "ipv6", flush=True)
    while True:
        c, a = s.accept(); print("accepted", port, a, flush=True); c.close()
for p in (29544, 29777, 40123):
    for fam in (socket.AF_INET,):
        threading.Thread(target=srv, args=(p, fam), daemon=True).start()
time.sleep(240)
PY
else
  for i in $(seq 1 60); do [ -s $R/ip ] && break; sleep 5; done
  SIP=$(cat $R/ip); sleep 20; echo "client $(hostname) -> $SIP"
  for p in 29544 29777 40123; do
    python3 -c "
import socket
s=socket.socket(); s.settimeout(8)
try: s.connect(('$SIP',$p)); print('port $p OK')
except Exception as e: print('port $p FAIL', e)"
  done
fi
