@echo off

setlocal
title Preprocessor

python preprocess.py -c configs/reflow.yaml
echo.
pause