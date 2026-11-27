@echo off
title GEE Data_Satelit & Meteo Sense SQLite Incremental Updater
echo ===========================================================================
echo  Pembaru Inkremental Data Satelit GEE (Data_Satelit CSV + SQLite Backend)
echo ===========================================================================
echo.
python "%~dp0gee_satelit_updater.py" --datasets all --stations all
echo.
echo Proses selesai. Tekan tombol apa saja untuk menutup...
pause >nul
