# waits up to $1 x 10 s, or until the driver stops
for i in $(seq $1); do pgrep -f "tester/driv[e]" >/dev/null || { echo "DRIVER STOPPED"; break; }; sleep 10; done
