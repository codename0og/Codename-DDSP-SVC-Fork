@echo off

setlocal
title DDSP-SVC Preprocessor

python preprocess.py -c configs/reflow.yaml
echo.
pause