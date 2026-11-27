# Script GEE — Incremental Updater (`Data_Satelit` + SQLite `databases/`)

Direktori ini berisi skrip pembaru data satelit & reanalisis berbasis Google Earth Engine (GEE) yang terhubung ke:
1. `D:\Github\Projek_Rainfall\Google_Earth_Engine\Data_Satelit\*.csv`
2. `D:\Github\Firebase_Database_Administrator\databases\` (`rain_sat.db` & `era5_data.db`)
3. Backend API `D:\Github\Meteo-Sense-Administrator\python_backend\` (`/api/gee/status` & `/api/jobs/gee-update`)

## Skrip Utama
- `gee_satelit_updater.py`: Menarik data inkremental dari koleksi GEE (`CHIRPS v3`, `GSMaP v8`, `IMERG v07`, `ERA5-Land`, `ERA5 Hourly`, `DeepMind PARDIG`, dan `PERSIANN-CDR`) lalu menggabungkannya ke CSV `Data_Satelit` secara atomik serta menyimpannya ke SQLite.
- `Update_Data_Satelit_GEE.bat`: Peluncur 1-klik Windows.

## Contoh Penggunaan CLI
```powershell
# Cek tanggal terakhir seluruh CSV & tabel SQLite
python d:\Github\Projek_Rainfall\Google_Earth_Engine\Script_GEE\gee_satelit_updater.py --status

# Update inkremental semua dataset ke Data_Satelit CSV dan SQLite (semua stasiun AWS)
python d:\Github\Projek_Rainfall\Google_Earth_Engine\Script_GEE\gee_satelit_updater.py --datasets all --stations all

# Update khusus IMERG & ERA5-Land beserta arsip NetCDF Projek_Downscale
python d:\Github\Projek_Rainfall\Google_Earth_Engine\Script_GEE\gee_satelit_updater.py --datasets imerg era5_land --sync-netcdf
```
