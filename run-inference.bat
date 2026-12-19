@echo off

setlocal
title DDSP-SVC Inference

python main_reflow.py ^
  -i path\to\input_vocal.wav ^
  -m path\to\your\model.pt ^
  -o path\to\output.wav ^
  -k 0 ^
  -id 1 ^
  -step 20 ^
  -method dopri5 ^
  -ts 0.0 ^
  -seed 1234 ^
  -rtol 3e-4 ^
  -atol 3e-6 ^
  -max-nfe 1000

echo.
pause