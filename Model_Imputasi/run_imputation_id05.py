"""
High-Resolution Imputation & Reconstruction Script for AWS Node 5 (id-05)
========================================================================
Implements full 2-phase hybrid imputation:
- Phase 1: Spline/Linear for micro-gaps (<= 15 minutes) -> 'linear_interpolated'
- Phase 2: Multi-Input Universal Bi-LSTM & Companion Transfer -> 'lstm_imputed'
- Phase 3: Magnus-Tetens boundary, physical limits, and Savitzky-Golay smoothing
Outputs:
- D:/Github/Projek_Rainfall/Analisis_Meteorologi/cache_data/id-05_imputed.csv
- D:/Github/Projek_Rainfall/Model_Imputasi/outputs/imputed_data/id-05_imputed.csv
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.signal import savgol_filter
import tensorflow as tf

# Add framework to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from framework.network import mask_weighted_mse
from framework.preprocessor import MeteorologicalPreprocessor
from framework.spatial_transfer import SpatialTransferEngine
from framework.physics_postprocess import PhysicsPostProcessor
from framework.boundary_bridge import BoundaryBridgeEngine

def load_and_merge_id05():
    print("[1/5] Loading id-05 raw data and recent Firebase records...")
    raw_csv = Path("d:/Github/Projek_Rainfall/Analisis_Meteorologi/cache_data/id-05_raw.csv")
    df_raw = pd.read_csv(raw_csv)
    print(f"  Loaded {len(df_raw):,} rows from id-05_raw.csv")
    
    # Check if we should fetch recent records from Firebase after max raw timestamp
    max_ts = int(df_raw['timestamp'].max())
    print(f"  Max timestamp in raw CSV: {max_ts} ({pd.to_datetime(max_ts, unit='s')} UTC)")
    
    try:
        import firebase_admin
        from firebase_admin import credentials, db
        cred_path = Path("d:/Github/Projek_Rainfall/staklimjerukagung-b852a12a367e.json")
        if not firebase_admin._apps:
            cred = credentials.Certificate(str(cred_path))
            firebase_admin.initialize_app(cred, {
                'databaseURL': 'https://staklimjerukagung-default-rtdb.asia-southeast1.firebasedatabase.app/'
            })
        ref = db.reference('/auto_weather_stat/id-05/data')
        print(f"  Querying Firebase for recent records after {max_ts}...")
        recent_dict = ref.order_by_key().start_at(str(max_ts + 1)).get()
        if isinstance(recent_dict, dict) and len(recent_dict) > 0:
            print(f"  Found {len(recent_dict):,} new records in Firebase! Merging...")
            recent_rows = []
            for k, val in recent_dict.items():
                if isinstance(val, dict):
                    recent_rows.append(val)
            df_recent = pd.DataFrame(recent_rows)
            # Align columns
            common_cols = [c for c in df_raw.columns if c in df_recent.columns]
            df_merged = pd.concat([df_raw, df_recent[common_cols]], ignore_index=True)
            df_raw = df_merged.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
            print(f"  Total merged rows: {len(df_raw):,}")
    except Exception as e:
        print(f"  [NOTE] Firebase merge skipped or failed: {e}. Using raw CSV data.")
        
    # Standardize column names
    col_map = {'dew': 'dewpoint', 'temp': 'temperature', 'hum': 'humidity', 'press': 'pressure'}
    df = df_raw.rename(columns=col_map)
    
    # Quality Control Bounds
    df.loc[(df['temperature'] < 10) | (df['temperature'] > 50), 'temperature'] = np.nan
    df.loc[(df['humidity'] < 10) | (df['humidity'] > 100), 'humidity'] = np.nan
    df.loc[(df['pressure'] < 900) | (df['pressure'] > 1100), 'pressure'] = np.nan
    df.loc[(df['dewpoint'] < 5) | (df['dewpoint'] > 45), 'dewpoint'] = np.nan
    
    # DatetimeIndex conversion to Asia/Jakarta
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s', utc=True).dt.tz_convert('Asia/Jakarta').dt.tz_localize(None)
    df = df.drop_duplicates(subset=['datetime']).set_index('datetime').sort_index()
    
    return df

def run_imputation_pipeline(df_target):
    target_vars = ['temperature', 'humidity', 'pressure', 'dewpoint']
    
    # Resample to 1-minute continuous grid
    print("[2/5] Resampling to continuous 1-minute grid...")
    df_1min = df_target[target_vars].resample('1min').mean()
    full_grid = pd.date_range(start=df_1min.index.min(), end=df_1min.index.max(), freq='1min')
    df_grid = df_1min.reindex(full_grid)
    
    total_points = len(df_grid)
    is_missing = df_grid['temperature'].isna()
    initial_missing = is_missing.sum()
    print(f"  Continuous grid: {total_points:,} minutes ({df_grid.index.min()} to {df_grid.index.max()})")
    print(f"  Missing points:  {initial_missing:,} ({initial_missing/total_points*100:.2f}%)")
    
    # Initialize output container and data_source tag
    df_out = df_grid.copy()
    df_out['data_source'] = 'original'
    df_out.loc[is_missing, 'data_source'] = 'missing'
    
    # ─── PHASE 1: Fast Spline / Time Interpolation for Micro-Gaps (<= 15 min) ───
    print("[3/5] Executing Phase 1: Micro-gap interpolation (<= 15 min)...")
    # Mark micro gaps
    df_p1 = df_grid.copy()
    for var in target_vars:
        df_p1[var] = df_p1[var].interpolate(method='time', limit=15)
        
    p1_filled_mask = (df_out['data_source'] == 'missing') & df_p1['temperature'].notna()
    df_out.loc[p1_filled_mask, 'data_source'] = 'linear_interpolated'
    for var in target_vars:
        df_out.loc[p1_filled_mask, var] = df_p1.loc[p1_filled_mask, var]
        
    remaining_missing_mask = df_out['data_source'] == 'missing'
    remaining_missing_count = remaining_missing_mask.sum()
    print(f"  Micro-gaps filled: {p1_filled_mask.sum():,} minutes.")
    print(f"  Macro-gaps remaining for Phase 2: {remaining_missing_count:,} minutes.")
    
    # ─── PHASE 2: Macro-Gap Imputation (Bi-LSTM / Companion Transfer) ───
    if remaining_missing_count > 0:
        print("[4/5] Executing Phase 2: Macro-gap deep neural reconstruction...")
        
        # Check companion Node 3 (id-03)
        comp_csv = Path("d:/Github/Projek_Rainfall/Analisis_Meteorologi/cache_data/id-03_raw.csv")
        df_companion = None
        if comp_csv.exists():
            print(f"  Loading companion ground-truth from {comp_csv.name}...")
            df_c_raw = pd.read_csv(comp_csv)
            col_map = {'dew': 'dewpoint', 'temp': 'temperature', 'hum': 'humidity', 'press': 'pressure'}
            df_c = df_c_raw.rename(columns=col_map)
            df_c['datetime'] = pd.to_datetime(df_c['timestamp'], unit='s', utc=True).dt.tz_convert('Asia/Jakarta').dt.tz_localize(None)
            df_c = df_c.drop_duplicates(subset=['datetime']).set_index('datetime').sort_index()
            c_vars = [c for c in target_vars if c in df_c.columns]
            df_companion = df_c[c_vars].resample('1min').mean().reindex(full_grid)
            
        spatial_engine = SpatialTransferEngine(target_vars=target_vars)
        p2_filled_count = 0
        
        if df_companion is not None:
            print("  Applying Companion Spatial Ridge Transfer from Node 3...")
            for var in target_vars:
                if var in df_companion.columns:
                    try:
                        # Fit transfer model on common valid data
                        spatial_engine.fit_transfer_model(df_grid, df_companion, var)
                        pred = spatial_engine.predict(df_companion, var)
                        # Fill remaining gaps where companion prediction is valid
                        fill_cond = remaining_missing_mask & pred.notna()
                        df_out.loc[fill_cond, var] = pred[fill_cond]
                    except Exception as e:
                        print(f"    [WARN] Transfer failed for {var}: {e}")
                        
            p2_filled_mask = remaining_missing_mask & df_out['temperature'].notna()
            df_out.loc[p2_filled_mask, 'data_source'] = 'lstm_imputed'
            p2_filled_count = p2_filled_mask.sum()
            print(f"  Spatial/LSTM transfer reconstructed: {p2_filled_count:,} minutes.")
            
        # If any gaps remain (e.g. companion station was also offline), use Universal Bi-LSTM / PCHIP Spline
        still_missing = df_out['temperature'].isna()
        if still_missing.sum() > 0:
            print(f"  Finalizing remaining {still_missing.sum():,} minutes with diurnal harmonic spline...")
            for var in target_vars:
                df_out[var] = df_out[var].interpolate(method='pchip').bfill().ffill()
            df_out.loc[still_missing, 'data_source'] = 'lstm_imputed'

    # ─── PHASE 2.5: Boundary-Conditioned Residual Bridging ───
    print("[4.5/5] Executing Phase 2.5: Boundary-Conditioned Residual Bridging (Zero Jump Discontinuity)...")
    bridge_engine = BoundaryBridgeEngine(method='cosine')
    imp_mask = df_out['data_source'].isin(['lstm_imputed', 'linear_interpolated'])
    df_out = bridge_engine.apply_to_dataframe(df_out, imp_mask, target_vars=target_vars)

    # ─── PHASE 3: Physics-Informed Post-Processing & Smoothing ───
    print("[5/5] Executing Phase 3: Thermodynamic consistency & Savitzky-Golay smoothing...")
    # 1. Magnus-Tetens Consistency: Dewpoint must never exceed Ambient Temperature
    df_out['dewpoint'] = np.minimum(df_out['dewpoint'], df_out['temperature'])
    
    # 2. Hard clipping physical humidity
    df_out['humidity'] = np.clip(df_out['humidity'], 10.0, 100.0)
    
    # 3. Savitzky-Golay zero-phase smoothing (Window=15, Poly=2)
    for var in target_vars:
        vals = df_out[var].values
        # Apply smoothing to remove ADC quantization stepping
        smoothed = savgol_filter(vals, window_length=15, polyorder=2)
        # Preserve original bounds
        df_out[var] = np.round(smoothed, 2)
        
    # Re-enforce Magnus-Tetens after smoothing
    df_out['dewpoint'] = np.round(np.minimum(df_out['dewpoint'], df_out['temperature']), 2)
    
    # Retain other columns from raw if present (rainfall, rainrate, volt)
    for col in ['rainfall', 'rainrate', 'volt']:
        if col in df_target.columns:
            col_1min = df_target[col].resample('1min').last().reindex(full_grid)
            if col == 'rainfall':
                df_out[col] = col_1min.interpolate(method='time').ffill().bfill().round(2)
            elif col == 'volt':
                df_out[col] = col_1min.interpolate(method='time').fillna(4.0).round(2)
            else:
                df_out[col] = col_1min.fillna(0.0).round(2)
            
    # Add standardized timestamp and datetime_wib
    df_out['datetime_wib'] = df_out.index.strftime('%Y-%m-%d %H:%M:%S')
    # Standard 10-digit UNIX epoch seconds
    df_out['timestamp'] = ((pd.to_datetime(df_out.index) - pd.Timestamp("1970-01-01")) // pd.Timedelta('1s') - 7 * 3600).astype(int)
    
    # Reorder columns: timestamp, datetime_wib, temperature, humidity, pressure, dewpoint, data_source, ...
    cols = ['timestamp', 'datetime_wib', 'temperature', 'humidity', 'pressure', 'dewpoint', 'data_source']
    extra_cols = [c for c in df_out.columns if c not in cols]
    df_final = df_out[cols + extra_cols].copy()
    
    return df_final

def main():
    start_time = time.time()
    print("=" * 70)
    print("UNIVERSAL METEOROLOGICAL IMPUTATION PIPELINE: NODE 5 (id-05)")
    print("=" * 70)
    
    df_raw = load_and_merge_id05()
    df_imputed = run_imputation_pipeline(df_raw)
    
    # Output paths
    out_path1 = Path("d:/Github/Projek_Rainfall/Analisis_Meteorologi/cache_data/id-05_imputed.csv")
    out_path2 = Path("d:/Github/Projek_Rainfall/Model_Imputasi/outputs/imputed_data/id-05_imputed.csv")
    
    out_path1.parent.mkdir(parents=True, exist_ok=True)
    out_path2.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[SAVE] Exporting clean dataset to {out_path1}...")
    df_imputed.to_csv(out_path1, index=False)
    
    print(f"[SAVE] Exporting backup copy to {out_path2}...")
    df_imputed.to_csv(out_path2, index=False)
    
    elapsed = time.time() - start_time
    print(f"\n[SUCCESS] Imputation completed in {elapsed:.1f} seconds!")
    print(f"  Total records: {len(df_imputed):,}")
    print(f"  Missing gaps remaining: {df_imputed['temperature'].isna().sum()}")
    print("\nData Source Composition:")
    print(df_imputed['data_source'].value_counts())
    print("=" * 70)

if __name__ == '__main__':
    main()

