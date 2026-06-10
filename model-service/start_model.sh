#!/bin/bash
cd /root/autodl-tmp/project_root
pgrep -f "[s]erve_student.py" >/dev/null && { echo already running; exit 0; }
setsid /root/miniconda3/bin/python serve_student.py > serve.log 2>&1 < /dev/null &
sleep 6
tail -n 5 serve.log
