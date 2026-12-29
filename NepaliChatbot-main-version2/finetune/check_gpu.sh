#!/bin/bash
# Free memory per GPU; FREE means >= 8 GB available.
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | \
while IFS=', ' read i used total util; do free=$((total-used)); s=busy; [ $free -ge 8192 ] && s=FREE; echo "GPU $i: ${free} MiB free, ${util}% load -> $s"; done
