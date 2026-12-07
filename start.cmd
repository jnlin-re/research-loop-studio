@echo off
powershell -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
if %ERRORLEVEL% NEQ 0 (
  echo.
  echo [AutoResearch Studio] 服务异常退出，错误码: %ERRORLEVEL%
  pause
)
