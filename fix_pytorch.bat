@echo off
echo Fixing PyTorch installation for Windows...
echo.

echo Uninstalling existing PyTorch...
.venv\Scripts\python.exe -m pip uninstall -y torch torchvision torchaudio

echo.
echo Installing PyTorch CPU-only version for Windows...
.venv\Scripts\python.exe -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu

echo.
echo Reinstalling other dependencies...
.venv\Scripts\python.exe -m pip install -r requirements.txt

echo.
echo Done! Try running main.py again.
