@echo off

setlocal
title Trainer

python train_reflow.py -c configs\reflow.yaml
echo.
pause