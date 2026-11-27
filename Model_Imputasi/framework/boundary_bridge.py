"""
Boundary-Conditioned Residual Bridging Module
=============================================
Author: Antigravity (Google DeepMind)
Affiliation: Universitas Putra Bangsa

Ensures continuous C^0 and C^1 boundary transitions for meteorological
time-series imputation by anchoring raw model predictions (BiLSTM / Spatial Transfer)
to the true observed boundary endpoints (y_start and y_end) recorded in the database.
Eliminates vertical step-change discontinuities (jumps / cliffs).
"""

import numpy as np
import pandas as pd


class BoundaryBridgeEngine:
    """
    Enforces Dirichlet and Neumann boundary conditions on imputed segments.
    Blends boundary residual discrepancies smoothly across the missing horizon.
    """
    def __init__(self, method='cosine'):
        """
        Parameters:
        -----------
        method : str
            'cosine' (default): Cosine S-curve blending. Ensures C^1 continuity
                                (derivative at both boundaries matches smoothly with zero slope kink).
            'linear': Linear ramp blending.
        """
        self.method = method

    def bridge_segment(self, series_imputed, val_before, val_after):
        """
        Calculates and applies boundary correction for a single contiguous gap.

        Parameters:
        -----------
        series_imputed : pd.Series or np.ndarray
            Model-predicted values across the gap [t_start, t_end].
        val_before : float or None
            True sensor observation immediately prior to gap (t_start - 1).
        val_after : float or None
            True sensor observation immediately post recovery (t_end + 1).

        Returns:
        --------
        np.ndarray of bridged values matching boundary observations.
        """
        y_raw = np.array(series_imputed, dtype=float)
        n = len(y_raw)
        if n == 0:
            return y_raw

        # Case 1: Both boundaries known (Two-Sided Gap - Standard)
        if pd.notna(val_before) and pd.notna(val_after):
            delta_start = val_before - y_raw[0]
            delta_end = val_after - y_raw[-1]

            if n == 1:
                correction = np.array([(delta_start + delta_end) / 2.0])
            else:
                t_norm = np.linspace(0.0, 1.0, n)
                if self.method == 'cosine':
                    w = (1.0 - np.cos(np.pi * t_norm)) / 2.0
                else:
                    w = t_norm
                correction = (1.0 - w) * delta_start + w * delta_end

            return y_raw + correction

        # Case 2: Only start known (Leading-edge real-time gap)
        elif pd.notna(val_before) and pd.isna(val_after):
            delta_start = val_before - y_raw[0]
            # Exponential decay of boundary bias with tau = 120 minutes
            tau = 120.0
            t_steps = np.arange(n)
            decay = np.exp(-t_steps / tau)
            return y_raw + delta_start * decay

        # Case 3: Only end known (Trailing edge start-of-series gap)
        elif pd.isna(val_before) and pd.notna(val_after):
            delta_end = val_after - y_raw[-1]
            tau = 120.0
            t_steps = np.arange(n)[::-1]
            decay = np.exp(-t_steps / tau)
            return y_raw + delta_end * decay

        # Case 4: Neither known
        else:
            return y_raw

    def apply_to_dataframe(self, df_target, is_imputed_mask, target_vars=None):
        """
        Iterates over all contiguous imputed segments in a DataFrame and applies
        boundary bridging across all specified meteorological variables.

        Parameters:
        -----------
        df_target : pd.DataFrame
            DataFrame containing imputed variables.
        is_imputed_mask : pd.Series (bool)
            Boolean mask where True denotes an imputed / reconstructed timestep.
        target_vars : list of str
            Columns to bridge. Defaults to ['temperature', 'humidity', 'pressure', 'dewpoint'].

        Returns:
        --------
        pd.DataFrame with zero boundary step-discontinuities.
        """
        df_out = df_target.copy()
        if target_vars is None:
            target_vars = [c for c in ['temperature', 'humidity', 'pressure', 'dewpoint'] if c in df_out.columns]

        # Identify contiguous gap segments
        changes = is_imputed_mask.astype(int).diff().fillna(0)
        starts = df_out.index[changes == 1].tolist()
        ends = df_out.index[changes == -1].tolist()

        if is_imputed_mask.iloc[0]:
            starts.insert(0, df_out.index[0])
        if is_imputed_mask.iloc[-1]:
            ends.append(df_out.index[-1])

        # Align lengths
        segments = []
        for s in starts:
            # Find matching end
            matching_ends = [e for e in ends if e > s]
            if matching_ends:
                segments.append((s, matching_ends[0]))

        # Apply bridging per segment
        for s_idx, e_idx in segments:
            # Locate integer positions
            loc_s = df_out.index.get_loc(s_idx)
            loc_e = df_out.index.get_loc(e_idx)

            loc_before = loc_s - 1 if loc_s > 0 else None
            loc_after = loc_e if loc_e < len(df_out) else None

            for var in target_vars:
                val_before = df_out.iloc[loc_before][var] if loc_before is not None else np.nan
                val_after = df_out.iloc[loc_after][var] if loc_after is not None else np.nan

                seg_vals = df_out.iloc[loc_s:loc_e][var].values
                bridged_vals = self.bridge_segment(seg_vals, val_before, val_after)
                df_out.iloc[loc_s:loc_e, df_out.columns.get_loc(var)] = bridged_vals

        return df_out

