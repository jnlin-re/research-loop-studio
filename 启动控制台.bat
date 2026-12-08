@echo off
title AutoResearch Loop Studio (Port 4173)
cd /d "%~dp0"
echo Starting AutoResearch Loop Studio independently of T3 Code...
powershell -NoExit -ExecutionPolicy Bypass -File "%~dp0start.ps1"
