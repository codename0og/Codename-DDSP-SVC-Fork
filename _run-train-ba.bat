@echo off

setlocal
title DDSP-SVC Born-Again Trainer

python train_reflow.py -c configs\reflow_ba.yaml
echo.
pause