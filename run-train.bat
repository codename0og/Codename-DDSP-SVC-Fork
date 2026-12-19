@echo off

setlocal
title DDSP-SVC Trainer

python train_reflow.py -c configs\reflow.yaml
echo.
pause