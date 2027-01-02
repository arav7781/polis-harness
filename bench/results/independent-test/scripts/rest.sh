# everything that needs no model server, one after the other, nothing beside it; a finished step leaves a mark and is skipped next time
. ~/w/env.sh; unset PYTHONPATH; cd $R; M=~/w/results/marks; L=~/w/results/logs; mkdir -p $M $L
while pgrep -f "tester/driv[e]_public" > /dev/null; do sleep 10; done
step() { n=$1; shift; [ -e $M/$n ] && return; echo "$(date -u +%H:%M) $n start"; if "$@" > $L/$n.log 2>&1; then date -u > $M/$n; echo "$(date -u +%H:%M) $n done"; else echo "$(date -u +%H:%M) $n FAILED $?"; fi
  mkdir -p /mnt/project-files/polis/independent-test/results/repo; cp -r bench/results/goal bench/results/harnesses bench/results/memory ~/w/results/marks ~/w/results/logs /mnt/project-files/polis/independent-test/results/repo/ 2>/dev/null; }
grep -q "^LEFT 0" ~/w/tester/public.out || echo "public runs unfinished"
bash bench/slm/serve.sh stop
crew() { for p in $(pgrep -f "results-dir .*/retr-crewai-262k"); do kill -$1 $p; done; }
ret() { $PY -m bench.slm.run_mab --retrieval-only --systems $1 --pools $2 --results-dir ~/w/results/$3; }
step retrieval_a ret polis,langgraph,autogen,search 6k,32k,262k retr-others
step retrieval_b ret crewai 6k,32k retr-crewai
step longmemeval $PY -m bench.memory.longmemeval
step memory_locomo $PY -m bench.memory.run_all --full --fresh --only locomo
crew STOP          # from here on times count: the slow CrewAI retrieval waits
step goal_scripted $PY ~/w/tester/drive_scripted.py 2000
for b in overhead scale fanout contention crash zombie; do step h_$b $PY -m bench.harnesses.run_all --full --only $b --no-report; done
step memory_micro $PY -m bench.memory.run_all --full --fresh --only micro
step memory_swarm $PY -m bench.memory.run_all --full --fresh --only swarm
step core $PY -m bench.memory.core
step polis_bench $PY -m polis.bench --workers 8 16 32 64 --fault-rate 0.1 --tasks 200 --seeds 3 --routing-workers 16 32
crew CONT
echo "$(date -u +%H:%M) REST-DONE"
