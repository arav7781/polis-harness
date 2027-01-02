# starts the model server if it is down, then the driver. The llama.cpp build goes with the processor (see hosts.json).
. ~/w/env.sh; cd $R; MODE=${3:-start}; [ $MODE = start ] && PORT=11434 || PORT=11435
if grep -q amx_int8 /proc/cpuinfo; then B=llama-amx; else B=llama-avx512; fi
if [ "$(readlink $SLM_DIR/llama.cpp)" != $B ]; then echo "PROCESSOR CHANGED: needs $B, a decision first"; exit 3; fi
if [ "$(cat ~/w/tester/mode 2>/dev/null)" != $MODE ] || ! curl -s -m 20 --noproxy 127.0.0.1 http://127.0.0.1:$PORT/health | grep -q ok; then
  bash bench/slm/serve.sh stop; pkill -x llama-server
  for i in $(seq 60); do pgrep -x llama-server > /dev/null || break; sleep 2; done
  bash bench/slm/serve.sh $MODE || exit 1
  echo $MODE > ~/w/tester/mode
fi
exec $PY ~/w/tester/${1:-drive_goal.py} ${2:-117}
