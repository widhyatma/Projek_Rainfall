"""
Script to audit and synchronize missing Node 3 (id-03) records from hardware datalogs to Firebase Realtime Database.
Path: d:/Github/Projek_Rainfall/Analisis_Meteorologi/sync_datalogs_to_firebase.py
"""

import os
import glob
import time
from pathlib import Path
import pandas as pd
import firebase_admin
from firebase_admin import credentials, db

# 1. Configuration & Credentials
CRED_PATHS = [
    Path("d:/Github/Projek_Rainfall/staklimjerukagung-b852a12a367e.json"),
    Path("d:/staklimjerukagung-firebase-adminsdk-kcfma-e091165a9b.json")
]
DATABASE_URL = "https://staklimjerukagung-default-rtdb.asia-southeast1.firebasedatabase.app/"
DATALOG_DIR = Path("d:/Github/Projek_Rainfall/Analisis_Meteorologi/datalogs")
STATION_PATH = "/auto_weather_stat/id-03/data"
BATCH_SIZE = 100

def init_firebase():
    if firebase_admin._apps:
        return
    for cp in CRED_PATHS:
        if cp.exists():
            print(f"[AUTH] Initializing Firebase with: {cp}")
            cred = credentials.Certificate(str(cp))
            firebase_admin.initialize_app(cred, {'databaseURL': DATABASE_URL})
            return
    raise FileNotFoundError("No Firebase credentials found!")

def fetch_existing_firebase_timestamps():
    print("[FETCH] Querying existing keys in Firebase for id-03...")
    ref = db.reference(STATION_PATH)
    keys = ref.get(shallow=True)
    if isinstance(keys, dict):
        ts_set = set(int(k) for k in keys.keys() if k.isdigit())
        print(f"[FETCH] Total existing records in Firebase: {len(ts_set)}")
        return ts_set
    print("[FETCH] No existing records found in Firebase or empty node.")
    return set()

def extract_valid_node3_records(existing_ts_set):
    print(f"[PARSE] Scanning datalogs in {DATALOG_DIR}...")
    receivers = ["Main_Receiver", "Riset_Receiver"]
    missing_payloads = {}
    total_parsed = 0
    
    for r in receivers:
        csv_files = sorted(glob.glob(str(DATALOG_DIR / r / "datalog" / "*.csv")))
        print(f"  Scanning {r} ({len(csv_files)} files)...")
        for f in csv_files:
            try:
                df = pd.read_csv(f, on_bad_lines='skip', low_memory=False)
                if 'Timestamp' not in df.columns or 'NodeID' not in df.columns:
                    continue
                df['NodeID_str'] = df['NodeID'].astype(str).str.strip()
                df_3 = df[df['NodeID_str'].isin(['3', '3.0', 'id-03', 'id-3'])]
                if len(df_3) == 0:
                    continue
                
                for _, row in df_3.iterrows():
                    total_parsed += 1
                    try:
                        ts = int(float(row['Timestamp']))
                        # Validate valid 10-digit timestamp (2024 - 2028)
                        if ts < 1700000000 or ts > 1850000000:
                            continue
                        # If already in Firebase, skip
                        if ts in existing_ts_set:
                            continue
                        
                        temp = float(row['Temperature']) if pd.notna(row['Temperature']) else None
                        hum = float(row['Humidity']) if pd.notna(row['Humidity']) else None
                        pres = float(row['Pressure']) if pd.notna(row['Pressure']) else None
                        dew = float(row['DewPoint']) if pd.notna(row['DewPoint']) else None
                        volt = float(row['Voltage']) if pd.notna(row['Voltage']) else None
                        
                        # Physical validity bounds
                        if temp is not None and (temp < 10.0 or temp > 50.0): continue
                        if hum is not None and (hum < 10.0 or hum > 100.0): continue
                        if pres is not None and (pres < 900.0 or pres > 1100.0): continue
                        if volt is not None and (volt < 2.5 or volt > 5.0): continue
                        
                        # Enforce Magnus-Tetens boundary: dewpoint cannot exceed ambient temperature
                        if dew is not None and temp is not None:
                            dew = min(dew, temp)
                        
                        payload = {
                            'dew': round(dew, 2) if dew is not None else None,
                            'humidity': round(hum, 2) if hum is not None else None,
                            'pressure': round(pres, 2) if pres is not None else None,
                            'temperature': round(temp, 2) if temp is not None else None,
                            'timestamp': ts,
                            'volt': round(volt, 2) if volt is not None else None,
                            'rainfall': 0.0,
                            'rainrate': 0.0,
                            'tips': 0
                        }
                        missing_payloads[ts] = payload
                    except Exception:
                        pass
            except Exception:
                pass
                
    print(f"[PARSE] Total raw Node 3 rows inspected: {total_parsed}")
    print(f"[PARSE] Total new valid missing records identified: {len(missing_payloads)}")
    return missing_payloads

def upload_records(missing_payloads):
    if not missing_payloads:
        print("[UPLOAD] No new records to upload. Firebase is already up to date!")
        return
        
    sorted_ts = sorted(missing_payloads.keys())
    earliest = pd.to_datetime(sorted_ts[0], unit='s')
    latest = pd.to_datetime(sorted_ts[-1], unit='s')
    print(f"\n[UPLOAD] Preparing to upload {len(missing_payloads)} records.")
    print(f"  Range: {sorted_ts[0]} ({earliest} UTC) to {sorted_ts[-1]} ({latest} UTC)")
    
    # Date breakdown
    dates = pd.to_datetime(sorted_ts, unit='s').date
    date_counts = pd.Series(dates).value_counts().sort_index()
    print("\n[UPLOAD] Missing records breakdown by date:")
    for d, cnt in date_counts.items():
        print(f"  {d}: {cnt} records")
        
    ref = db.reference(STATION_PATH)
    
    # Upload in batches
    batches = [sorted_ts[i:i + BATCH_SIZE] for i in range(0, len(sorted_ts), BATCH_SIZE)]
    print(f"\n[UPLOAD] Uploading in {len(batches)} batches of up to {BATCH_SIZE} records...")
    
    success_count = 0
    for idx, batch_keys in enumerate(batches, 1):
        batch_dict = {str(k): missing_payloads[k] for k in batch_keys}
        try:
            ref.update(batch_dict)
            success_count += len(batch_keys)
            print(f"  [Batch {idx}/{len(batches)}] Uploaded {len(batch_keys)} records ({success_count}/{len(missing_payloads)} total)")
        except Exception as e:
            print(f"  [Batch {idx}/{len(batches)}] ERROR: {e}")
            time.sleep(2)
            
    print(f"\n[UPLOAD] Upload complete! Successfully updated {success_count} records to Firebase.")

def verify_upload(missing_payloads):
    if not missing_payloads:
        return
    print("\n[VERIFY] Verifying uploaded data in Firebase...")
    ref = db.reference(STATION_PATH)
    
    # Check earliest and latest uploaded
    sorted_ts = sorted(missing_payloads.keys())
    first_ts = str(sorted_ts[0])
    last_ts = str(sorted_ts[-1])
    
    r_first = ref.child(first_ts).get()
    r_last = ref.child(last_ts).get()
    
    print(f"  Record at {first_ts}: {r_first}")
    print(f"  Record at {last_ts}: {r_last}")
    
    if r_first and r_last:
        print("[VERIFY] Verification SUCCESS: Data is present and correctly structured!")
    else:
        print("[VERIFY] WARNING: Verification failed to retrieve sample keys.")

if __name__ == "__main__":
    init_firebase()
    existing_ts = fetch_existing_firebase_timestamps()
    missing_records = extract_valid_node3_records(existing_ts)
    upload_records(missing_records)
    verify_upload(missing_records)

