#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
GEE Satelit & Reanalisis Incremental Updater
Lokasi: d:\Github\Projek_Rainfall\Google_Earth_Engine\Script_GEE\gee_satelit_updater.py

Fungsi Utama:
1. Memperbarui secara inkremental seluruh CSV di:
   D:\Github\Projek_Rainfall\Google_Earth_Engine\Data_Satelit\
   - Data_Curah_Hujan_Kebumen.csv (CHIRPS_RNL, CHIRPS_SAT, GSMaP, IMERG, PERSIANN, ERA5, ERA5_LAND harian)
   - ERA5_Land_Standard_Units_TimeSeries.csv (ECMWF/ERA5_LAND/HOURLY)
   - ERA5_Hourly_All_Requested_Features.csv (ECMWF/ERA5/HOURLY)
   - Rainfall_GSMaP_TimeSeries_UNIX.csv (JAXA/GPM_L3/GSMaP/v8/operational)
   - Rainfall_IMERG_TimeSeries_UNIX.csv (NASA/GPM_L3/IMERG_V07)
   - Rainfall_PARDIG_15Min_TimeSeries_UNIX.csv (Google DeepMind PARDIG_1_NRT / LR)
2. Memperbarui basis data SQLite Meteo Sense secara langsung & atomik di:
   D:\Github\Firebase_Database_Administrator\databases\
   - rain_sat.db (tabel: chirps_daily, gsmap_hourly, imerg_precip, pardig_15min)
   - era5_data.db (tabel: era5_hourly)
3. Opsional (--sync-netcdf): Menjalankan skrip pengunduhan NetCDF grid di
   D:\Github\Projek_Downscale\ (GEE_CHIRPS.py, GEE_ERA5_Land.py, GEE_GSMAP.py, GEE_IMERG.py, GEE_PARDIG.py).
"""

import argparse
import json
import math
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd

# ── KONFIGURASI PATH EKOSISTEM ──────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GEE_ROOT_DIR = os.path.dirname(SCRIPT_DIR)
PROJEK_RAINFALL_DIR = os.path.dirname(GEE_ROOT_DIR)
DEFAULT_DATA_SATELIT_DIR = os.environ.get(
    "DATA_SATELIT_DIR",
    os.path.join(GEE_ROOT_DIR, "Data_Satelit"),
)
DEFAULT_DOWNSCALE_DIR = os.environ.get(
    "PROJEK_DOWNSCALE_DIR",
    r"D:\Github\Projek_Downscale",
)
FIREBASE_ADMIN_DIR = os.environ.get(
    "FIREBASE_ADMIN_CORE_DIR",
    r"D:\Github\Firebase_Database_Administrator",
)
DEFAULT_DATABASES_DIR = os.environ.get(
    "SQLITE_DB_DIR",
    os.path.join(FIREBASE_ADMIN_DIR, "databases"),
)
DEFAULT_RAIN_SAT_DB = os.path.join(DEFAULT_DATABASES_DIR, "rain_sat.db")
DEFAULT_ERA5_DB = os.path.join(DEFAULT_DATABASES_DIR, "era5_data.db")

SA_CANDIDATES = [
    os.path.join(PROJEK_RAINFALL_DIR, "staklimjerukagung-b852a12a367e.json"),
    os.path.join(GEE_ROOT_DIR, "staklimjerukagung-b852a12a367e.json"),
    os.path.join(DEFAULT_DOWNSCALE_DIR, "staklimjerukagung-b852a12a367e.json"),
    os.path.join(SCRIPT_DIR, "staklimjerukagung-b852a12a367e.json"),
]

# Koordinat Stasiun AWS Kebumen (konsisten dengan python_backend/core/era5_client.py)
STATION_COORDS: Dict[str, Dict[str, Any]] = {
    "id-01": {"lat": -7.736663, "lon": 109.646058, "name": "Jerukagung Utama"},
    "id-02": {"lat": -7.736663, "lon": 109.646058, "name": "Klirong Benchmark"},
    "id-03": {"lat": -7.736663, "lon": 109.646058, "name": "Jerukagung Timur"},
    "id-04": {"lat": -7.736663, "lon": 109.646058, "name": "Kebumen Selatan"},
    "id-05": {"lat": -7.736663, "lon": 109.646058, "name": "Gombong / Sruweng"},
    "id-11": {"lat": -7.736663, "lon": 109.646058, "name": "Pos Pengamatan Khusus"},
}

ALL_DATASETS = ["chirps", "gsmap", "imerg", "era5_land", "era5_hourly", "pardig", "persiann"]

CSV_FILENAMES = {
    "daily_kebumen": "Data_Curah_Hujan_Kebumen.csv",
    "era5_hourly": "ERA5_Hourly_All_Requested_Features.csv",
    "era5_land": "ERA5_Land_Standard_Units_TimeSeries.csv",
    "gsmap": "Rainfall_GSMaP_TimeSeries_UNIX.csv",
    "imerg": "Rainfall_IMERG_TimeSeries_UNIX.csv",
    "pardig": "Rainfall_PARDIG_15Min_TimeSeries_UNIX.csv",
}

STATE_FILENAME = ".gee_sync_state.json"


# ── UTILITAS WAKTU, KALKULASI FISIKA & FILE ATOMIK ──────────────────────────────
def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _magnus_rh(temp_c: pd.Series, dew_c: pd.Series) -> pd.Series:
    """Relative Humidity (%) menggunakan konstanta Magnus-Tetens (17.625, 243.04)."""
    t = pd.to_numeric(temp_c, errors="coerce")
    td = pd.to_numeric(dew_c, errors="coerce")
    es = np.exp((17.625 * t) / (243.04 + t))
    e = np.exp((17.625 * td) / (243.04 + td))
    return (100.0 * (e / es)).clip(0.0, 100.0)


def _wind_speed_dir(u: pd.Series, v: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Konversi komponen angin zonal U & meridional V (m/s) -> kecepatan & arah meteorologis (derajat)."""
    u_val = pd.to_numeric(u, errors="coerce")
    v_val = pd.to_numeric(v, errors="coerce")
    speed = np.hypot(u_val, v_val)
    # Meteorologis: arah asal tiupan angin (0=Utara, 90=Timur, 180=Selatan, 270=Barat)
    deg = (np.degrees(np.arctan2(-u_val, -v_val)) + 360.0) % 360.0
    return speed, deg


def _read_state(data_dir: str) -> Dict[str, Any]:
    path = os.path.join(data_dir, STATE_FILENAME)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _write_state(data_dir: str, state: Dict[str, Any]) -> None:
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, STATE_FILENAME)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def _atomic_write_csv(df: pd.DataFrame, csv_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    tmp = csv_path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, csv_path)


def _merge_timeseries_csv(
    csv_path: str,
    df_new: pd.DataFrame,
    cols_order: List[str],
    key_col: str = "datetime_utc",
) -> Tuple[int, Optional[str]]:
    """Menggabungkan DataFrame baru ke CSV secara atomik, deduplikasi pada key_col, sort ascending."""
    if df_new.empty:
        return 0, None

    df_clean = df_new.copy()
    for c in cols_order:
        if c not in df_clean.columns:
            df_clean[c] = np.nan
    df_clean = df_clean[cols_order]

    before_rows = 0
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        df_old = pd.read_csv(csv_path)
        before_rows = len(df_old)
        # Normalisasi datetime_utc bila ada format tak seragam
        if key_col in df_old.columns:
            df_old[key_col] = pd.to_datetime(df_old[key_col], utc=True, errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
            df_old = df_old.dropna(subset=[key_col])
        combined = pd.concat([df_old, df_clean], ignore_index=True)
    else:
        combined = df_clean

    combined[key_col] = pd.to_datetime(combined[key_col], utc=True, errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    combined = combined.dropna(subset=[key_col])
    combined = combined.drop_duplicates(subset=[key_col], keep="last")
    combined = combined.sort_values(key_col).reset_index(drop=True)

    if "unixtime" in combined.columns:
        dt_utc = pd.to_datetime(combined[key_col], utc=True)
        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        combined["unixtime"] = ((dt_utc - epoch).dt.total_seconds().round().astype("int64") * 1000)  # milliseconds

    combined = combined[cols_order]
    _atomic_write_csv(combined, csv_path)
    added_or_updated = max(len(df_clean), len(combined) - before_rows)
    last_dt = str(combined[key_col].iloc[-1]) if not combined.empty else None
    return int(added_or_updated), last_dt


def _fast_csv_tail_date(csv_path: str, dt_col: str = "datetime_utc") -> Tuple[Optional[str], int]:
    """Membaca baris akhir & estimasi jumlah baris CSV tanpa memuat seluruh 80MB CSV ke RAM."""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return None, 0
    try:
        with open(csv_path, "rb") as f:
            line_count = sum(1 for _ in f) - 1
            f.seek(0)
            header = f.readline().decode("utf-8", errors="ignore").strip().split(",")
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - 4096))
            tail_lines = [ln.strip() for ln in f.read().decode("utf-8", errors="ignore").splitlines() if ln.strip()]
        if dt_col in header and tail_lines:
            idx = header.index(dt_col)
            last_parts = tail_lines[-1].split(",")
            if len(last_parts) > idx:
                return last_parts[idx], max(0, line_count)
    except Exception:
        pass
    return None, 0


# ── INISIALISASI GOOGLE EARTH ENGINE ────────────────────────────────────────────
def init_earth_engine(sa_path: Optional[str] = None, project_id: str = "staklimjerukagung") -> str:
    """Menginisialisasi Earth Engine API via Service Account JSON atau OAuth lokal."""
    import ee
    from google.oauth2.service_account import Credentials

    candidates = ([sa_path] if sa_path else []) + SA_CANDIDATES
    for cand in candidates:
        if cand and os.path.exists(cand):
            with open(cand, "r", encoding="utf-8") as f:
                sa_info = json.load(f)
            creds = Credentials.from_service_account_info(
                sa_info, scopes=["https://www.googleapis.com/auth/earthengine"]
            )
            proj = sa_info.get("project_id", project_id)
            ee.Initialize(credentials=creds, project=proj)
            return f"service_account:{os.path.basename(cand)} ({proj})"

    try:
        ee.Initialize(project=project_id)
        return f"default:{project_id}"
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project_id)
        return f"oauth:{project_id}"


def _ee_get_region_chunked(
    collection_id: str,
    bands: List[str],
    lat: float,
    lon: float,
    start_dt: datetime,
    end_dt: datetime,
    scale_m: int,
    chunk_days: int = 30,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> pd.DataFrame:
    """
    Mengekstrak time-series titik dari GEE ImageCollection secara bertahap (chunked)
    agar selalu jauh di bawah batas 5.000 baris `getRegion()` GEE.
    """
    import ee

    pt = ee.Geometry.Point([float(lon), float(lat)])
    cur = start_dt
    frames: List[pd.DataFrame] = []

    while cur < end_dt:
        nxt = min(end_dt, cur + timedelta(days=chunk_days))
        s_str = cur.strftime("%Y-%m-%dT%H:%M:%S")
        e_str = nxt.strftime("%Y-%m-%dT%H:%M:%S")
        if progress_cb:
            progress_cb(f"GEE getRegion {collection_id} [{s_str[:10]}..{e_str[:10]}]")

        col = (
            ee.ImageCollection(collection_id)
            .filterBounds(pt)
            .filterDate(s_str, e_str)
            .select(bands)
        )
        rows = col.getRegion(pt, scale_m).getInfo()
        if rows and len(rows) > 1:
            hdr = rows[0]
            df_part = pd.DataFrame(rows[1:], columns=hdr)
            frames.append(df_part)
        cur = nxt

    if not frames:
        return pd.DataFrame(columns=["time", *bands])

    df_all = pd.concat(frames, ignore_index=True)
    df_all["time"] = pd.to_numeric(df_all["time"], errors="coerce")
    df_all = df_all.dropna(subset=["time"]).sort_values("time").drop_duplicates(subset=["time"], keep="last")
    df_all["dt_utc"] = pd.to_datetime(df_all["time"], unit="ms", utc=True)
    df_all["datetime_utc"] = df_all["dt_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_all["unixtime_sec"] = (df_all["time"].astype("int64") // 1000).astype("int64")
    df_all["unixtime_ms"] = df_all["time"].astype("int64")
    return df_all.reset_index(drop=True)


# ── HELPER SQLITE LANGSUNG (rain_sat.db & era5_data.db) ─────────────────────────
def _ensure_sqlite_bridge(databases_dir: str) -> Tuple[Any, Any, Any, Any, Any]:
    """Memuat kelas DB langsung dari Meteo-Sense-Administrator/python_backend/core bila ada, atau fallback SQLite standar."""
    web_backend_dir = os.environ.get(
        "METEO_WEB_BACKEND_DIR",
        r"D:\Github\Meteo-Sense-Administrator\python_backend",
    )
    pkg_dir = (
        web_backend_dir
        if os.path.isdir(os.path.join(web_backend_dir, "core"))
        else os.path.join(FIREBASE_ADMIN_DIR, "MeteoSenseAdmin")
    )
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    from core.era5_db import Era5Database
    from core.satellite_db import (
        ChirpsDatabase,
        GsmapDatabase,
        ImergDatabase,
        PardigDatabase,
    )

    era5_db = Era5Database(os.path.join(databases_dir, "era5_data.db"))
    rain_sat_path = os.path.join(databases_dir, "rain_sat.db")
    return (
        era5_db,
        ChirpsDatabase(rain_sat_path),
        GsmapDatabase(rain_sat_path),
        ImergDatabase(rain_sat_path),
        PardigDatabase(rain_sat_path),
    )


def _sqlite_max_utc(db_path: str, table: str, where_sql: str = "") -> Optional[datetime]:
    if not os.path.exists(db_path):
        return None
    try:
        with sqlite3.connect(db_path, timeout=30.0) as conn:
            row = conn.execute(f"SELECT MAX(unixtime) FROM {table} {where_sql}").fetchone()
            if row and row[0] is not None:
                return datetime.fromtimestamp(int(row[0]), timezone.utc)
    except Exception:
        pass
    return None


# ── STATUS AUDITOR ──────────────────────────────────────────────────────────────
def get_gee_sync_status(
    data_satelit_dir: str = DEFAULT_DATA_SATELIT_DIR,
    databases_dir: str = DEFAULT_DATABASES_DIR,
) -> Dict[str, Any]:
    """Menginspeksi status tanggal terakhir semua CSV di Data_Satelit dan SQLite di databases/."""
    csv_status: Dict[str, Any] = {}
    for key, fname in CSV_FILENAMES.items():
        fp = os.path.join(data_satelit_dir, fname)
        exists = os.path.exists(fp)
        size_mb = round(os.path.getsize(fp) / (1024 * 1024), 2) if exists else 0.0
        last_dt, row_cnt = _fast_csv_tail_date(fp, "datetime_utc") if exists else (None, 0)
        csv_status[key] = {
            "filename": fname,
            "path": fp,
            "exists": exists,
            "size_mb": size_mb,
            "approx_rows": row_cnt,
            "last_datetime_utc": last_dt,
        }

    # Detail per-kolom Data_Curah_Hujan_Kebumen.csv (non-zero terakhir)
    kebumen_fp = os.path.join(data_satelit_dir, CSV_FILENAMES["daily_kebumen"])
    if os.path.exists(kebumen_fp):
        try:
            df_k = pd.read_csv(kebumen_fp)
            col_tails = {}
            for c in ["CHIRPS_RNL", "CHIRPS_SAT", "CHIRPS_FNL", "GSMaP", "IMERG", "PERSIANN", "ERA5", "ERA5_LAND"]:
                if c in df_k.columns:
                    nz = df_k[pd.to_numeric(df_k[c], errors="coerce").fillna(0) > 0]
                    col_tails[c] = str(nz["datetime_utc"].iloc[-1]) if not nz.empty else None
            csv_status["daily_kebumen"]["column_last_nonzero_utc"] = col_tails
        except Exception:
            pass

    rain_sat_path = os.path.join(databases_dir, "rain_sat.db")
    era5_path = os.path.join(databases_dir, "era5_data.db")
    sqlite_status: Dict[str, Any] = {}

    for label, dbp, tbl, extra_where in [
        ("chirps_rnl", rain_sat_path, "chirps_daily", "WHERE variant='chirps_rnl'"),
        ("chirps_sat", rain_sat_path, "chirps_daily", "WHERE variant='chirps_sat'"),
        ("gsmap_hourly", rain_sat_path, "gsmap_hourly", ""),
        ("imerg_precip", rain_sat_path, "imerg_precip", ""),
        ("pardig_15min", rain_sat_path, "pardig_15min", ""),
        ("era5_hourly", era5_path, "era5_hourly", ""),
    ]:
        cnt = 0
        max_dt = None
        if os.path.exists(dbp):
            try:
                with sqlite3.connect(dbp, timeout=30.0) as conn:
                    r = conn.execute(f"SELECT COUNT(*), MAX(unixtime) FROM {tbl} {extra_where}").fetchone()
                    if r:
                        cnt = int(r[0] or 0)
                        if r[1] is not None:
                            max_dt = datetime.fromtimestamp(int(r[1]), timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                pass
        sqlite_status[label] = {"rows": cnt, "max_datetime_utc": max_dt, "db_path": dbp}

    sa_found = next((p for p in SA_CANDIDATES if os.path.exists(p)), None)
    return {
        "data_satelit_dir": data_satelit_dir,
        "databases_dir": databases_dir,
        "sa_json": sa_found,
        "gee_auth_ready": sa_found is not None,
        "state": _read_state(data_satelit_dir),
        "csv_files": csv_status,
        "sqlite_tables": sqlite_status,
        "checked_at_utc": _utc_now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ── MESIN INCREMENTAL UPDATER UTAMA ─────────────────────────────────────────────
def run_incremental_gee_update(
    datasets: Optional[List[str]] = None,
    station_ids: Optional[List[str]] = None,
    data_satelit_dir: str = DEFAULT_DATA_SATELIT_DIR,
    databases_dir: str = DEFAULT_DATABASES_DIR,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    update_csv: bool = True,
    update_sqlite: bool = True,
    sa_path: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Menarik data GEE inkremental untuk titik AWS & Kebumen, memperbarui CSV di Data_Satelit/
    dan memperbarui SQLite (rain_sat.db & era5_data.db) untuk Meteo Sense Administrator.
    """
    active_ds = datasets or list(ALL_DATASETS)
    if "all" in active_ds:
        active_ds = list(ALL_DATASETS)
    target_stations = station_ids or ["id-01"]
    if "all" in target_stations:
        target_stations = list(STATION_COORDS.keys())

    def _log(pct: float, msg: str) -> None:
        if progress_callback:
            progress_callback(pct, msg)
        else:
            print(f"[{pct:5.1f}%] {msg}")

    _log(2.0, "Menginisialisasi autentikasi Google Earth Engine...")
    auth_mode = init_earth_engine(sa_path=sa_path)
    _log(5.0, f"GEE terhubung ({auth_mode}). Memeriksa tanggal terakhir Data_Satelit & SQLite...")

    now_utc = _utc_now()
    end_dt = (
        datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
        if end_date
        else now_utc
    )
    end_dt = min(end_dt, now_utc + timedelta(minutes=1))

    def _parse_start(fallback_dt: datetime) -> datetime:
        if start_date:
            return datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return fallback_dt

    state = _read_state(data_satelit_dir)
    primary_coord = STATION_COORDS.get(target_stations[0], STATION_COORDS["id-01"])
    lat_0, lon_0 = primary_coord["lat"], primary_coord["lon"]

    era5_db, chirps_db, gsmap_db, imerg_db, pardig_db = (
        _ensure_sqlite_bridge(databases_dir) if update_sqlite else (None, None, None, None, None)
    )

    summary: Dict[str, Any] = {
        "auth_mode": auth_mode,
        "datasets_requested": active_ds,
        "stations": target_stations,
        "csv_updates": {},
        "sqlite_updates": {},
        "errors": {},
    }

    daily_rain_frames: Dict[str, pd.Series] = {}

    # ── 1. CHIRPS (RNL & SAT - Daily) ───────────────────────────────────────────
    if "chirps" in active_ds:
        try:
            _log(10.0, "Menarik pembaruan harian CHIRPS v3 (RNL & SAT)...")
            max_db = _sqlite_max_utc(os.path.join(databases_dir, "rain_sat.db"), "chirps_daily") if update_sqlite else None
            state_dt_str = state.get("chirps_last_utc")
            state_dt = datetime.strptime(state_dt_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) if state_dt_str else None
            ref_dt = max([d for d in [max_db, state_dt] if d is not None], default=datetime(2026, 8, 31, tzinfo=timezone.utc))
            s_dt = _parse_start(ref_dt - timedelta(days=2))

            for variant_key, col_id, col_name_csv in [
                ("chirps_rnl", "UCSB-CHC/CHIRPS/V3/DAILY_RNL", "CHIRPS_RNL"),
                ("chirps_sat", "UCSB-CHC/CHIRPS/V3/DAILY_SAT", "CHIRPS_SAT"),
            ]:
                df_ch = _ee_get_region_chunked(col_id, ["precipitation"], lat_0, lon_0, s_dt, end_dt, scale_m=5566, chunk_days=180)
                if not df_ch.empty:
                    df_ch["precipitation"] = pd.to_numeric(df_ch["precipitation"], errors="coerce").clip(lower=0.0)
                    s_daily = df_ch.set_index(df_ch["dt_utc"].dt.strftime("%Y-%m-%d 00:00:00"))["precipitation"]
                    daily_rain_frames[col_name_csv] = s_daily

                    if update_sqlite:
                        saved_total = 0
                        df_sql = pd.DataFrame({
                            "unixtime": df_ch["unixtime_sec"],
                            "datetime": df_ch["datetime_utc"],
                            "precipitation": df_ch["precipitation"],
                        })
                        for st_id in target_stations:
                            sc = STATION_COORDS[st_id]
                            saved_total += chirps_db.save_dataframe(df_sql, station_id=st_id, variant=variant_key, lat=sc["lat"], lon=sc["lon"])
                        summary["sqlite_updates"][variant_key] = saved_total
                    state["chirps_last_utc"] = str(df_ch["datetime_utc"].iloc[-1])
        except Exception as exc:
            summary["errors"]["chirps"] = str(exc)

    # ── 2. GSMaP (Hourly) ───────────────────────────────────────────────────────
    if "gsmap" in active_ds:
        try:
            _log(24.0, "Menarik pembaruan jam-jaman JAXA GSMaP v8...")
            csv_p = os.path.join(data_satelit_dir, CSV_FILENAMES["gsmap"])
            tail_str, _ = _fast_csv_tail_date(csv_p) if update_csv else (None, 0)
            csv_dt = datetime.strptime(tail_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) if tail_str else None
            db_dt = _sqlite_max_utc(os.path.join(databases_dir, "rain_sat.db"), "gsmap_hourly") if update_sqlite else None
            ref_dt = min([d for d in [csv_dt, db_dt] if d is not None], default=datetime(2026, 9, 25, tzinfo=timezone.utc))
            s_dt = _parse_start(ref_dt - timedelta(days=2))

            df_gs = _ee_get_region_chunked(
                "JAXA/GPM_L3/GSMaP/v8/operational",
                ["hourlyPrecipRate", "hourlyPrecipRateGC"],
                lat_0,
                lon_0,
                s_dt,
                end_dt,
                scale_m=11132,
                chunk_days=30,
            )
            if not df_gs.empty:
                df_gs["hourlyPrecipRate"] = pd.to_numeric(df_gs["hourlyPrecipRate"], errors="coerce").fillna(0.0).clip(lower=0.0)
                df_gs["hourlyPrecipRateGC"] = pd.to_numeric(df_gs["hourlyPrecipRateGC"], errors="coerce").fillna(0.0).clip(lower=0.0)

                if update_csv:
                    cnt_c, last_c = _merge_timeseries_csv(
                        csv_p,
                        df_gs.rename(columns={"unixtime_ms": "unixtime"}),
                        ["unixtime", "datetime_utc", "hourlyPrecipRate", "hourlyPrecipRateGC"],
                    )
                    summary["csv_updates"]["gsmap"] = {"rows": cnt_c, "last_utc": last_c}

                df_d = df_gs.set_index("dt_utc")["hourlyPrecipRateGC"].resample("1D").sum()
                daily_rain_frames["GSMaP"] = df_d.rename(lambda x: x.strftime("%Y-%m-%d 00:00:00"))

                if update_sqlite:
                    saved_total = 0
                    df_sql = pd.DataFrame({
                        "unixtime": df_gs["unixtime_sec"],
                        "datetime": df_gs["datetime_utc"],
                        "precipitation": df_gs["hourlyPrecipRateGC"],
                    })
                    for st_id in target_stations:
                        sc = STATION_COORDS[st_id]
                        saved_total += gsmap_db.save_dataframe(df_sql, station_id=st_id, lat=sc["lat"], lon=sc["lon"])
                    summary["sqlite_updates"]["gsmap_hourly"] = saved_total
                state["gsmap_last_utc"] = str(df_gs["datetime_utc"].iloc[-1])
        except Exception as exc:
            summary["errors"]["gsmap"] = str(exc)

    # ── 3. IMERG v07 (30-Min) ───────────────────────────────────────────────────
    if "imerg" in active_ds:
        try:
            _log(38.0, "Menarik pembaruan 30-menit NASA GPM IMERG v07...")
            csv_p = os.path.join(data_satelit_dir, CSV_FILENAMES["imerg"])
            tail_str, _ = _fast_csv_tail_date(csv_p) if update_csv else (None, 0)
            csv_dt = datetime.strptime(tail_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) if tail_str else None
            db_dt = _sqlite_max_utc(os.path.join(databases_dir, "rain_sat.db"), "imerg_precip") if update_sqlite else None
            ref_dt = min([d for d in [csv_dt, db_dt] if d is not None], default=datetime(2026, 9, 10, tzinfo=timezone.utc))
            s_dt = _parse_start(ref_dt - timedelta(days=2))

            df_im = _ee_get_region_chunked(
                "NASA/GPM_L3/IMERG_V07",
                ["precipitation", "randomError"],
                lat_0,
                lon_0,
                s_dt,
                end_dt,
                scale_m=11132,
                chunk_days=15,
            )
            if not df_im.empty:
                df_im["precipitation"] = pd.to_numeric(df_im["precipitation"], errors="coerce").fillna(0.0).clip(lower=0.0)
                df_im["randomError"] = pd.to_numeric(df_im["randomError"], errors="coerce")

                if update_csv:
                    cnt_c, last_c = _merge_timeseries_csv(
                        csv_p,
                        df_im.rename(columns={"unixtime_ms": "unixtime"}),
                        ["unixtime", "datetime_utc", "precipitation", "randomError"],
                    )
                    summary["csv_updates"]["imerg"] = {"rows": cnt_c, "last_utc": last_c}

                df_d = (df_im.set_index("dt_utc")["precipitation"] * 0.5).resample("1D").sum()
                daily_rain_frames["IMERG"] = df_d.rename(lambda x: x.strftime("%Y-%m-%d 00:00:00"))

                if update_sqlite:
                    saved_total = 0
                    df_sql = pd.DataFrame({
                        "unixtime": df_im["unixtime_sec"],
                        "datetime": df_im["datetime_utc"],
                        "precipitation": df_im["precipitation"],
                    })
                    for st_id in target_stations:
                        sc = STATION_COORDS[st_id]
                        saved_total += imerg_db.save_dataframe(df_sql, station_id=st_id, lat=sc["lat"], lon=sc["lon"])
                    summary["sqlite_updates"]["imerg_precip"] = saved_total
                state["imerg_last_utc"] = str(df_im["datetime_utc"].iloc[-1])
        except Exception as exc:
            summary["errors"]["imerg"] = str(exc)

    # ── 4. ERA5-Land (Hourly -> CSV + era5_data.db) ─────────────────────────────
    if "era5_land" in active_ds:
        try:
            _log(54.0, "Menarik pembaruan jam-jaman ECMWF ERA5-Land...")
            csv_p = os.path.join(data_satelit_dir, CSV_FILENAMES["era5_land"])
            tail_str, _ = _fast_csv_tail_date(csv_p) if update_csv else (None, 0)
            csv_dt = datetime.strptime(tail_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) if tail_str else None
            db_dt = _sqlite_max_utc(os.path.join(databases_dir, "era5_data.db"), "era5_hourly", "WHERE model_source='gee_era5_land'") if update_sqlite else None
            ref_dt = min([d for d in [csv_dt, db_dt] if d is not None], default=datetime(2026, 9, 23, tzinfo=timezone.utc))
            s_dt = _parse_start(ref_dt - timedelta(days=2))

            bands_el = [
                "temperature_2m",
                "dewpoint_temperature_2m",
                "u_component_of_wind_10m",
                "v_component_of_wind_10m",
                "surface_pressure",
                "total_precipitation_hourly",
                "surface_solar_radiation_downwards_hourly",
            ]
            df_el = _ee_get_region_chunked(
                "ECMWF/ERA5_LAND/HOURLY",
                bands_el,
                lat_0,
                lon_0,
                s_dt,
                end_dt,
                scale_m=11132,
                chunk_days=20,
            )
            if not df_el.empty:
                t_c = pd.to_numeric(df_el["temperature_2m"], errors="coerce") - 273.15
                td_c = pd.to_numeric(df_el["dewpoint_temperature_2m"], errors="coerce") - 273.15
                rh = _magnus_rh(t_c, td_c)
                p_hpa = pd.to_numeric(df_el["surface_pressure"], errors="coerce") / 100.0
                rain_mm = (pd.to_numeric(df_el["total_precipitation_hourly"], errors="coerce") * 1000.0).clip(lower=0.0)
                u_w = pd.to_numeric(df_el["u_component_of_wind_10m"], errors="coerce")
                v_w = pd.to_numeric(df_el["v_component_of_wind_10m"], errors="coerce")
                ssrd_wm2 = (pd.to_numeric(df_el["surface_solar_radiation_downwards_hourly"], errors="coerce") / 3600.0).clip(lower=0.0)
                ws, wd = _wind_speed_dir(u_w, v_w)

                df_csv_el = pd.DataFrame({
                    "unixtime": df_el["unixtime_ms"],
                    "datetime_utc": df_el["datetime_utc"],
                    "temperature_2m_C": t_c,
                    "dewpoint_temperature_2m_C": td_c,
                    "humidity_2m_pct": rh,
                    "u_component_of_wind_10m_ms": u_w,
                    "v_component_of_wind_10m_ms": v_w,
                    "surface_pressure_hPa": p_hpa,
                    "total_precipitation_hourly_mm": rain_mm,
                })
                if update_csv:
                    cnt_c, last_c = _merge_timeseries_csv(
                        csv_p,
                        df_csv_el,
                        [
                            "unixtime",
                            "datetime_utc",
                            "temperature_2m_C",
                            "dewpoint_temperature_2m_C",
                            "humidity_2m_pct",
                            "u_component_of_wind_10m_ms",
                            "v_component_of_wind_10m_ms",
                            "surface_pressure_hPa",
                            "total_precipitation_hourly_mm",
                        ],
                    )
                    summary["csv_updates"]["era5_land"] = {"rows": cnt_c, "last_utc": last_c}

                df_d = rain_mm.set_axis(df_el["dt_utc"]).resample("1D").sum()
                daily_rain_frames["ERA5_LAND"] = df_d.rename(lambda x: x.strftime("%Y-%m-%d 00:00:00"))

                if update_sqlite:
                    df_era_db = pd.DataFrame({
                        "unixtime": df_el["unixtime_sec"],
                        "datetime": df_el["datetime_utc"],
                        "temperature_2m": t_c.round(3),
                        "relative_humidity_2m": rh.round(2),
                        "dew_point_2m": td_c.round(3),
                        "surface_pressure": p_hpa.round(2),
                        "rain": rain_mm.round(4),
                        "wind_speed_10m": ws.round(3),
                        "wind_direction_10m": wd.round(1),
                        "solar_radiation": ssrd_wm2.round(2),
                        "model_source": "gee_era5_land",
                    })
                    summary["sqlite_updates"]["era5_data_db"] = era5_db.save_dataframe(df_era_db, lat=lat_0, lon=lon_0)
                state["era5_land_last_utc"] = str(df_el["datetime_utc"].iloc[-1])
        except Exception as exc:
            summary["errors"]["era5_land"] = str(exc)

    # ── 5. ERA5 Hourly All Features (ECMWF/ERA5/HOURLY) ─────────────────────────
    if "era5_hourly" in active_ds:
        try:
            _log(68.0, "Menarik pembaruan jam-jaman ECMWF ERA5 Reanalysis All Features...")
            csv_p = os.path.join(data_satelit_dir, CSV_FILENAMES["era5_hourly"])
            tail_str, _ = _fast_csv_tail_date(csv_p) if update_csv else (None, 0)
            csv_dt = datetime.strptime(tail_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) if tail_str else None
            s_dt = _parse_start((csv_dt - timedelta(days=2)) if csv_dt else datetime(2026, 9, 23, tzinfo=timezone.utc))

            bands_e5 = [
                "temperature_2m",
                "dewpoint_temperature_2m",
                "total_precipitation",
                "mean_sea_level_pressure",
                "u_component_of_wind_10m",
                "v_component_of_wind_10m",
                "total_cloud_cover",
                "convective_available_potential_energy",
                "total_column_water_vapour",
                "vertically_integrated_moisture_divergence",
                "total_sky_direct_solar_radiation_at_surface",
                "boundary_layer_height",
            ]
            df_e5 = _ee_get_region_chunked(
                "ECMWF/ERA5/HOURLY",
                bands_e5,
                lat_0,
                lon_0,
                s_dt,
                end_dt,
                scale_m=27830,
                chunk_days=20,
            )
            if not df_e5.empty:
                t_c = pd.to_numeric(df_e5["temperature_2m"], errors="coerce") - 273.15
                td_c = pd.to_numeric(df_e5["dewpoint_temperature_2m"], errors="coerce") - 273.15
                rh = _magnus_rh(t_c, td_c)
                rain_mm = (pd.to_numeric(df_e5["total_precipitation"], errors="coerce") * 1000.0).clip(lower=0.0)
                p_hpa = pd.to_numeric(df_e5["mean_sea_level_pressure"], errors="coerce") / 100.0
                df_csv_e5 = pd.DataFrame({
                    "unixtime": df_e5["unixtime_ms"],
                    "datetime_utc": df_e5["datetime_utc"],
                    "temperature": t_c,
                    "humidity": rh,
                    "dewpoint": td_c,
                    "rainrate": rain_mm,
                    "pressure": p_hpa,
                    "era5_u_wind": pd.to_numeric(df_e5["u_component_of_wind_10m"], errors="coerce"),
                    "era5_v_wind": pd.to_numeric(df_e5["v_component_of_wind_10m"], errors="coerce"),
                    "era5_cloud_cover": pd.to_numeric(df_e5["total_cloud_cover"], errors="coerce"),
                    "era5_cape": pd.to_numeric(df_e5["convective_available_potential_energy"], errors="coerce"),
                    "era5_tcwv": pd.to_numeric(df_e5["total_column_water_vapour"], errors="coerce"),
                    "era5_moisture_div": pd.to_numeric(df_e5["vertically_integrated_moisture_divergence"], errors="coerce"),
                    "era5_direct_rad": pd.to_numeric(df_e5["total_sky_direct_solar_radiation_at_surface"], errors="coerce"),
                    "era5_sunshine": pd.to_numeric(df_e5["boundary_layer_height"], errors="coerce"),
                })
                if update_csv:
                    cnt_c, last_c = _merge_timeseries_csv(
                        csv_p,
                        df_csv_e5,
                        [
                            "unixtime",
                            "datetime_utc",
                            "temperature",
                            "humidity",
                            "dewpoint",
                            "rainrate",
                            "pressure",
                            "era5_u_wind",
                            "era5_v_wind",
                            "era5_cloud_cover",
                            "era5_cape",
                            "era5_tcwv",
                            "era5_moisture_div",
                            "era5_direct_rad",
                            "era5_sunshine",
                        ],
                    )
                    summary["csv_updates"]["era5_hourly"] = {"rows": cnt_c, "last_utc": last_c}

                df_d = rain_mm.set_axis(df_e5["dt_utc"]).resample("1D").sum()
                daily_rain_frames["ERA5"] = df_d.rename(lambda x: x.strftime("%Y-%m-%d 00:00:00"))
                state["era5_hourly_last_utc"] = str(df_e5["datetime_utc"].iloc[-1])
        except Exception as exc:
            summary["errors"]["era5_hourly"] = str(exc)

    # ── 6. PARDIG 15-Menit (Google DeepMind) ────────────────────────────────────
    if "pardig" in active_ds:
        try:
            _log(80.0, "Menarik pembaruan 15-menit DeepMind PARDIG...")
            csv_p = os.path.join(data_satelit_dir, CSV_FILENAMES["pardig"])
            tail_str, _ = _fast_csv_tail_date(csv_p) if update_csv else (None, 0)
            csv_dt = datetime.strptime(tail_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) if tail_str else None
            db_dt = _sqlite_max_utc(os.path.join(databases_dir, "rain_sat.db"), "pardig_15min") if update_sqlite else None
            ref_dt = max([d for d in [csv_dt, db_dt] if d is not None], default=datetime(2026, 9, 1, tzinfo=timezone.utc))
            s_dt = _parse_start(ref_dt - timedelta(days=2))
            asset_id = (
                "projects/gcp-public-data-weathernext/assets/PARDIG_1_LR"
                if s_dt.year <= 2023 and end_dt.year <= 2023
                else "projects/gcp-public-data-weathernext/assets/PARDIG_1_NRT"
            )

            df_pd = _ee_get_region_chunked(
                asset_id,
                ["precipitation"],
                lat_0,
                lon_0,
                s_dt,
                end_dt,
                scale_m=11132,
                chunk_days=10,
            )
            if not df_pd.empty:
                df_pd["precipitation_mm"] = (pd.to_numeric(df_pd["precipitation"], errors="coerce").fillna(0.0) * 1000.0).clip(lower=0.0)
                if update_csv:
                    cnt_c, last_c = _merge_timeseries_csv(
                        csv_p,
                        df_pd[["unixtime_ms", "datetime_utc", "precipitation_mm"]].rename(
                            columns={"unixtime_ms": "unixtime", "precipitation_mm": "precipitation_mm"}
                        ),
                        ["unixtime", "datetime_utc", "precipitation_mm"],
                    )
                    summary["csv_updates"]["pardig"] = {"rows": cnt_c, "last_utc": last_c}

                if update_sqlite:
                    saved_total = 0
                    df_sql = pd.DataFrame({
                        "unixtime": df_pd["unixtime_sec"],
                        "datetime": df_pd["datetime_utc"],
                        "precipitation": df_pd["precipitation_mm"],
                    })
                    for st_id in target_stations:
                        sc = STATION_COORDS[st_id]
                        saved_total += pardig_db.save_dataframe(df_sql, station_id=st_id, lat=sc["lat"], lon=sc["lon"])
                    summary["sqlite_updates"]["pardig_15min"] = saved_total
                state["pardig_last_utc"] = str(df_pd["datetime_utc"].iloc[-1])
        except Exception as exc:
            summary["errors"]["pardig"] = f"Upstream GEE PARDIG error ({exc})"

    # ── 7. PERSIANN-CDR + Update Tabel Harian Terpadu Data_Curah_Hujan_Kebumen ──
    if "persiann" in active_ds:
        try:
            _log(88.0, "Menarik pembaruan NOAA PERSIANN-CDR...")
            s_dt = _parse_start(datetime(2026, 7, 1, tzinfo=timezone.utc))
            df_pr = _ee_get_region_chunked("NOAA/PERSIANN-CDR", ["precipitation"], lat_0, lon_0, s_dt, end_dt, scale_m=27830, chunk_days=180)
            if not df_pr.empty:
                df_pr["precipitation"] = pd.to_numeric(df_pr["precipitation"], errors="coerce").clip(lower=0.0)
                daily_rain_frames["PERSIANN"] = df_pr.set_index(df_pr["dt_utc"].dt.strftime("%Y-%m-%d 00:00:00"))["precipitation"]
                state["persiann_last_utc"] = str(df_pr["datetime_utc"].iloc[-1])
        except Exception as exc:
            summary["errors"]["persiann"] = str(exc)

    if update_csv and daily_rain_frames:
        _log(94.0, "Memperbarui tabel komparasi harian Data_Curah_Hujan_Kebumen.csv...")
        keb_fp = os.path.join(data_satelit_dir, CSV_FILENAMES["daily_kebumen"])
        if os.path.exists(keb_fp):
            df_keb = pd.read_csv(keb_fp)
            df_keb["datetime_utc"] = pd.to_datetime(df_keb["datetime_utc"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d 00:00:00")
            updated_cols = {}
            for col_name, ser in daily_rain_frames.items():
                if col_name not in df_keb.columns:
                    df_keb[col_name] = 0.0
                # Pastikan tanggal baru ditambahkan bila melampaui akhir tabel
                missing_idx = [d for d in ser.index if d not in set(df_keb["datetime_utc"].dropna())]
                if missing_idx:
                    add_rows = []
                    for d_str in missing_idx:
                        ts_ms = int(pd.to_datetime(d_str, utc=True).timestamp() * 1000)
                        row_d = {c: 0.0 for c in df_keb.columns}
                        row_d["unixtime"] = ts_ms
                        row_d["datetime_utc"] = d_str
                        add_rows.append(row_d)
                    df_keb = pd.concat([df_keb, pd.DataFrame(add_rows)], ignore_index=True)

                mapping = ser.to_dict()
                mask = df_keb["datetime_utc"].isin(mapping.keys())
                df_keb.loc[mask, col_name] = df_keb.loc[mask, "datetime_utc"].map(mapping)
                updated_cols[col_name] = int(mask.sum())

            df_keb = df_keb.sort_values("datetime_utc").drop_duplicates(subset=["datetime_utc"], keep="last").reset_index(drop=True)
            _atomic_write_csv(df_keb, keb_fp)
            summary["csv_updates"]["daily_kebumen"] = updated_cols

    _write_state(data_satelit_dir, state)
    _log(100.0, "Pembaruan GEE Data_Satelit & SQLite selesai.")
    return summary


def run_netcdf_sync_scripts(
    datasets: Optional[List[str]] = None,
    start_year: int = 2026,
    end_year: int = 2026,
    start_month: int = 1,
    end_month: int = 12,
    kabupaten: str = "kebumen",
) -> Dict[str, Any]:
    """Opsional memanggil 5 skrip GEE_*.py di D:/Github/Projek_Downscale untuk memperbarui arsip NetCDF."""
    script_map = {
        "chirps": ("GEE_CHIRPS.py", ["--variant", "all"]),
        "era5_land": ("GEE_ERA5_Land.py", []),
        "gsmap": ("GEE_GSMAP.py", []),
        "imerg": ("GEE_IMERG.py", ["--mode", "half-hourly"]),
        "pardig": ("GEE_PARDIG.py", []),
    }
    chosen = [d for d in (datasets or list(script_map.keys())) if d in script_map]
    results: Dict[str, Any] = {}
    for key in chosen:
        fname, extra = script_map[key]
        script_path = os.path.join(DEFAULT_DOWNSCALE_DIR, fname)
        if not os.path.exists(script_path):
            results[key] = {"status": "missing", "path": script_path}
            continue
        cmd = [
            sys.executable,
            script_path,
            "--kabupaten",
            kabupaten,
            "--start-year",
            str(start_year),
            "--end-year",
            str(end_year),
            "--start-month",
            str(start_month),
            "--end-month",
            str(end_month),
            *extra,
        ]
        proc = subprocess.run(cmd, cwd=DEFAULT_DOWNSCALE_DIR, capture_output=True, text=True)
        results[key] = {
            "returncode": proc.returncode,
            "stdout_tail": "\n".join(proc.stdout.splitlines()[-8:]),
            "stderr_tail": "\n".join(proc.stderr.splitlines()[-5:]),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pembaru Inkremental Data Satelit GEE (Data_Satelit CSV + SQLite Meteo Sense)"
    )
    parser.add_argument("--status", action="store_true", help="Tampilkan tanggal terakhir CSV & SQLite lalu keluar")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        choices=[*ALL_DATASETS, "all"],
        help="Dataset yang akan diperbarui (default: all)",
    )
    parser.add_argument(
        "--stations",
        nargs="+",
        default=["all"],
        help="Station ID untuk rain_sat.db (contoh: id-01 id-02 atau all)",
    )
    parser.add_argument("--start-date", type=str, default=None, help="Tanggal mulai UTC (YYYY-MM-DD), opsional")
    parser.add_argument("--end-date", type=str, default=None, help="Tanggal akhir UTC (YYYY-MM-DD), opsional")
    parser.add_argument("--skip-csv", action="store_true", help="Lewati pembaruan CSV Data_Satelit")
    parser.add_argument("--skip-sqlite", action="store_true", help="Lewati pembaruan database SQLite")
    parser.add_argument("--service-account", type=str, default=None, help="Path file JSON Service Account GEE")
    parser.add_argument("--sync-netcdf", action="store_true", help="Sekaligus jalankan GEE_*.py NetCDF di Projek_Downscale")
    args = parser.parse_args()

    if args.status:
        st = get_gee_sync_status()
        print(json.dumps(st, indent=2, default=str))
        return

    res = run_incremental_gee_update(
        datasets=args.datasets,
        station_ids=args.stations,
        start_date=args.start_date,
        end_date=args.end_date,
        update_csv=not args.skip_csv,
        update_sqlite=not args.skip_sqlite,
        sa_path=args.service_account,
    )
    if args.sync_netcdf:
        yr = _utc_now().year
        res["netcdf_sync"] = run_netcdf_sync_scripts(datasets=args.datasets, start_year=yr, end_year=yr)

    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
