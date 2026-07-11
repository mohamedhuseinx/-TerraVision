@echo off
title TerraVision - Land Intelligence Platform
cd /d "%~dp0"

echo.
echo  ████████╗███████╗██████╗ ██████╗  █████╗ ██╗   ██╗██╗███████╗██╗ ██████╗ ███╗   ██╗
echo  ╚══██╔══╝██╔════╝██╔══██╗██╔══██╗██╔══██╗██║   ██║██║██╔════╝██║██╔═══██╗████╗  ██║
echo     ██║   █████╗  ██████╔╝██████╔╝███████║██║   ██║██║███████╗██║██║   ██║██╔██╗ ██║
echo     ██║   ██╔══╝  ██╔══██╗██╔══██╗██╔══██║╚██╗ ██╔╝██║╚════██║██║██║   ██║██║╚██╗██║
echo     ██║   ███████╗██║  ██║██║  ██║██║  ██║ ╚████╔╝ ██║███████║██║╚██████╔╝██║ ╚████║
echo     ╚═╝   ╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝
echo.
echo  Sentinel-2 Land Intelligence Platform
echo  ────────────────────────────────────────────────────────
echo.

set STREAMLIT=C:\Users\MOHAMED\anaconda3\Scripts\streamlit.exe

echo  [INFO] Launching TerraVision on http://localhost:8501
echo.

"%STREAMLIT%" run app.py --server.port 8501 --server.headless false --browser.gatherUsageStats false --theme.base dark

pause
