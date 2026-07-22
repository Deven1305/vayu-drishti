@echo off
REM ===========================================================================
REM  run_live_update.bat — refresh live data + regenerate today's forecasts.
REM  Fetches current met/CAMS (+ forecast) for every city, rebuilds TABLE-A,
REM  reloads the DB predictions with issue_date = TODAY.
REM
REM  Run manually:              run_live_update.bat
REM  Schedule every 12 h (one-time setup, run this ONCE in an admin prompt):
REM    schtasks /create /tn "VayuDrishti-LiveUpdate" /tr "\"%~f0\"" ^
REM      /sc HOURLY /mo 12 /st 06:00 /f
REM  Remove it later:  schtasks /delete /tn "VayuDrishti-LiveUpdate" /f
REM ===========================================================================
call conda activate aqi
cd /d D:\Deven\1_Hackathon\ISRO\aqi_hcho_india
python 00_download\live_update.py >> outputs\live_update_cron.log 2>&1
echo [%date% %time%] live_update done >> outputs\live_update_cron.log
