@echo off
:: DeepScout launcher — clears stale .pyc cache then runs fresh
cd /d "%~dp0"
python -B main.py %*
