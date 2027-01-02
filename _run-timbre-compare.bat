@echo off

setlocal
title Timbre Leak Compare
cd /d "%~dp0"

python timbre_compare_gui.py
echo.
pause