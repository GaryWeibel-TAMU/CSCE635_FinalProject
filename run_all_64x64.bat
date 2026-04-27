@echo off
REM Run training for all four 32x32 model variants.
REM Requires Python to be on the PATH and train.py in the same folder.

setlocal

echo Training no-memory PPO on 32x32...
python train.py --seq_len 0 --grid-size 64

echo Training PPO8 on 32x32...
python train.py --seq_len 8 --grid-size 64

echo Training PPO8 with L2 on 32x32...
python train.py --seq_len 8 --grid-size 64 --l2

echo Training PPO16 on 32x32...
python train.py --seq_len 16 --grid-size 64

echo All 32x32 training runs completed.
endlocal
