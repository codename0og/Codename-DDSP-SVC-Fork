@echo off

setlocal
title DDSP-SVC Inference

python main_reflow.py ^
-i Input_Name.wav ^
-m exp\reflow-test\finetuned_model.pt ^
-o Output_Name.wav ^
-k 0 ^
-f 0 ^
-id 1 ^
-step 20 ^
-method dopri5 ^
-ts 0.0 ^
-seed 1234 ^
-ts 0.0 ^
-rtol 3e-4 ^
-atol 3e-6 ^
-max-nfe 2000

echo.
pause