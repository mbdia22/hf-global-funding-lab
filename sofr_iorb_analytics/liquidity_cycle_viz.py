import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime, timedelta
import os
import ssl

# Disable SSL verification for FRED
ssl._create_default_https_context = ssl._create_unverified_context

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
sns.set_style("darkgrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

OUTPUT_DIR = "."

# -----------------------------------------------------------------------------
# 1. Data Strategy (The "Stitch" Method)
# -----------------------------------------------------------------------------

def fetch_historical_data():
    """
    Part A: Historical Reality (2019–2024)
    Fetches daily/weekly/monthly data from FRED via direct CSV and aligns to daily.
    """
    start_date = datetime(2019, 1, 1)
    end_date = datetime(2024, 12, 31)
    
    # Series IDs
    series_ids = {
        'SOFR': 'SOFR',
        'IORB': 'IORB',
        'IOER': 'IOER', # Added for pre-2021 backfill
        'RRP': 'RRPONTSYD',
        'TGA': 'WTREGEN',
        'Reserves': 'TOTRESNS'
    }
    
    print("Fetching data from FRED (Direct CSV)...")
    try:
        df_merged = pd.DataFrame(index=pd.date_range(start=start_date, end=end_date, freq='D'))
        
        for name, fred_id in series_ids.items():
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}"
            print(f"Downloading {name} ({fred_id})...")
            
            # Read CSV
            # Use index_col=0 (first column is always Date in FRED CSVs)
            temp_df = pd.read_csv(url, index_col=0, parse_dates=True)
            
            # Filter for our date range
            temp_df = temp_df.sort_index()
            # Rename column to our friendly name
            temp_df.columns = [name]
            
            # Handle '.' as NaN
            temp_df[name] = pd.to_numeric(temp_df[name], errors='coerce')
            
            # Merge
            df_merged = df_merged.join(temp_df, how='left')
            
        # Backfill IORB with IOER
        df_merged['IORB'] = df_merged['IORB'].fillna(df_merged['IOER'])
        # Drop IOER column
        df_merged = df_merged.drop(columns=['IOER'])
            
        # Resample/Interpolate
        # TGA (Weekly) and Reserves (Monthly) need interpolation
        # We'll interpolate everything to be safe, but respect the nature of the data
        
        # Interpolate TGA and Reserves linearly
        df_merged['TGA'] = df_merged['TGA'].interpolate(method='linear')
        df_merged['Reserves'] = df_merged['Reserves'].interpolate(method='linear')
        
        # Forward fill the rest (Rates, RRP)
        df_merged = df_merged.ffill()
        
        # Drop rows before 2019 just in case
        df_merged = df_merged[df_merged.index >= start_date]
        
        # Calculate Spread
        df_merged['Spread'] = (df_merged['SOFR'] - df_merged['IORB']) * 100 # in bps
        
        return df_merged
        
    except Exception as e:
        print(f"Error fetching data: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_2025_scenario(last_historical_row):
    """
    Part B: The "Nov 2025" Forensic Data (2025–Present)
    Stitches synthetic data based on forensic anchors.
    """
    print("Generating 2025 Scenario Data...")
    
    # Timeframe: Jan 1, 2025 to Dec 31, 2025
    dates = pd.date_range(start='2025-01-01', end='2025-12-31', freq='D')
    df_2025 = pd.DataFrame(index=dates)
    
    # Anchors
    # Start (Jan 1): Continue from last historical point
    start_tga = last_historical_row['TGA'] if not pd.isna(last_historical_row['TGA']) else 700
    start_rrp = last_historical_row['RRP'] if not pd.isna(last_historical_row['RRP']) else 500
    start_reserves = last_historical_row['Reserves'] if not pd.isna(last_historical_row['Reserves']) else 3000
    start_sofr = last_historical_row['SOFR'] if not pd.isna(last_historical_row['SOFR']) else 4.8
    start_iorb = last_historical_row['IORB'] if not pd.isna(last_historical_row['IORB']) else 4.9
    
    # Target (Oct 31, 2025)
    # TGA hits $1.0T
    # RRP hits $22B
    # SOFR spikes to 5.15% (+35bps spread)
    
    oct_31_idx = df_2025.index.get_loc('2025-10-31')
    
    # Create synthetic series
    n = len(dates)
    
    # 1. TGA: Linear ramp to 1000 by Oct, then hold/noise
    tga_series = np.linspace(start_tga, 1000, oct_31_idx + 1)
    # Extend to end of year (stable/high)
    tga_remaining = np.linspace(1000, 1100, n - (oct_31_idx + 1))
    df_2025['TGA'] = np.concatenate([tga_series, tga_remaining])
    
    # 2. RRP: Linear decay to 22 by Oct
    rrp_series = np.linspace(start_rrp, 22, oct_31_idx + 1)
    rrp_remaining = np.linspace(22, 0, n - (oct_31_idx + 1)) # Drains completely
    df_2025['RRP'] = np.concatenate([rrp_series, rrp_remaining])
    df_2025['RRP'] = df_2025['RRP'].clip(lower=0)
    
    # 3. Reserves: The "Bathtub" Logic
    # Assume Total Liquidity (Reserves + RRP + TGA) is roughly constant (QT ends or slows)
    # Or model the drain: Reserves absorb the TGA increase once RRP is gone?
    # Let's use a constant total liquidity assumption from the start of 2025 to derive Reserves.
    total_liquidity = start_reserves + start_rrp + start_tga
    df_2025['Reserves'] = total_liquidity - df_2025['TGA'] - df_2025['RRP']
    
    # 4. Rates (SOFR, IORB)
    # IORB: Assume flat or slight cut? Let's keep it flat at start level to isolate the spread spike.
    # If start_iorb is 4.9, let's hold it.
    df_2025['IORB'] = start_iorb
    
    # SOFR: Flat/Tracking IORB until Oct shock
    # Normal spread is ~ -5 to +5 bps.
    # Oct 31 spike to 5.15%. If IORB is 4.9, spread is +25bps. 
    # User said "SOFR spikes to 5.15% (+35bps spread)".
    # This implies IORB must be 4.80%. 
    # Let's adjust IORB to 4.80% for the scenario if needed, or just force the spread.
    # Let's force the Spread directly.
    
    # Spread Logic
    # Jan-Sept: ~ -5 bps (abundance)
    # Oct: Spike to +35 bps
    spread_series = np.full(n, -5.0)
    
    # Create the spike ramp in October
    # Oct 1 to Oct 31
    oct_1_idx = df_2025.index.get_loc('2025-10-01')
    ramp_len = oct_31_idx - oct_1_idx
    spread_series[oct_1_idx:oct_31_idx] = np.linspace(-5, 35, ramp_len)
    spread_series[oct_31_idx] = 35.0 # The Peak
    
    # Post-spike: elevated but calming?
    spread_series[oct_31_idx+1:] = np.linspace(35, 10, n - (oct_31_idx + 1))
    
    df_2025['Spread'] = spread_series
    df_2025['SOFR'] = df_2025['IORB'] + (df_2025['Spread'] / 100.0)
    
    return df_2025

# -----------------------------------------------------------------------------
# 2. Visualizations
# -----------------------------------------------------------------------------

def plot_twin_peaks(df):
    """
    Chart 1: The "Twin Peaks" of Stress (Time Series)
    """
    print("Plotting Twin Peaks...")
    plt.figure(figsize=(12, 6))
    
    # Plot Spread
    sns.lineplot(data=df, x=df.index, y='Spread', color='#E74C3C', linewidth=1.5)
    
    # Highlight 0 line
    plt.axhline(0, color='white', linestyle='-', linewidth=0.8, alpha=0.5)
    
    p1 = None
    p2 = None

    # Annotate Sept 2019
    # Find max in Sept 2019
    subset_2019 = df['2019-09-01':'2019-09-30']
    if not subset_2019.empty and not subset_2019['Spread'].isna().all():
        peak_2019_date = subset_2019['Spread'].idxmax()
        peak_2019_val = subset_2019['Spread'].max()
        
        if not pd.isna(peak_2019_date):
            plt.annotate('Repo Crisis\n(Sept 2019)', 
                         xy=(peak_2019_date, peak_2019_val), 
                         xytext=(peak_2019_date, peak_2019_val + 50),
                         arrowprops=dict(facecolor='white', shrink=0.05),
                         color='white', ha='center', fontsize=10, fontweight='bold')
            p1 = (peak_2019_date, peak_2019_val)

    # Annotate Oct 2025
    subset_2025 = df['2025-10-01':'2025-11-30']
    if not subset_2025.empty and not subset_2025['Spread'].isna().all():
        peak_2025_date = subset_2025['Spread'].idxmax()
        peak_2025_val = subset_2025['Spread'].max()
        
        if not pd.isna(peak_2025_date):
            plt.annotate('Liquidity Shock\n(Nov 2025)', 
                         xy=(peak_2025_date, peak_2025_val), 
                         xytext=(peak_2025_date, peak_2025_val + 50),
                         arrowprops=dict(facecolor='white', shrink=0.05),
                         color='white', ha='center', fontsize=10, fontweight='bold')
            p2 = (peak_2025_date, peak_2025_val)

    # Connect the peaks
    if p1 and p2:
        plt.plot([p1[0], p2[0]], [p1[1], p2[1]], color='white', linestyle=':', linewidth=1.5, alpha=0.7)
        # Label the line
        mid_date = p1[0] + (p2[0] - p1[0]) / 2
        mid_val = (p1[1] + p2[1]) / 2
        plt.text(mid_date, mid_val + 10, "The Return to Scarcity", color='white', ha='center', fontsize=10, style='italic', backgroundcolor='#2C3E50')

    plt.title('The "Twin Peaks" of Stress: SOFR - IORB Spread', fontsize=14, color='white', pad=20)
    plt.ylabel('Spread (bps)', fontsize=12, color='white')
    plt.xlabel('Year', fontsize=12, color='white')
    plt.xticks(color='white')
    plt.yticks(color='white')
    
    # Dark background tweaks
    plt.gca().set_facecolor('#2C3E50')
    plt.gcf().set_facecolor('#2C3E50')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'spread_cycles.png'), dpi=300, bbox_inches='tight')
    print("Saved spread_cycles.png")
    plt.close()

def plot_liquidity_bathtub(df):
    """
    Chart 2: The Liquidity "Bathtub" (Stacked Area)
    """
    print("Plotting Liquidity Bathtub...")
    plt.figure(figsize=(12, 6))
    
    # Data for stackplot
    # Ensure no NaNs
    df_clean = df.fillna(0)
    
    # X axis
    x = df_clean.index
    
    # Layers
    y1 = df_clean['Reserves']
    y2 = df_clean['RRP']
    y3 = df_clean['TGA']
    
    # Colors: Reserves (Blue), RRP (Green), TGA (Red)
    colors = ['#2980B9', '#27AE60', '#C0392B']
    labels = ['Bank Reserves', 'Reverse Repo (RRP)', 'TGA']
    
    plt.stackplot(x, y1, y2, y3, labels=labels, colors=colors, alpha=0.9)
    
    plt.title('The Liquidity "Bathtub": Where is the Cash Hiding?', fontsize=14, color='white', pad=20)
    plt.ylabel('Billions ($)', fontsize=12, color='white')
    plt.xlabel('Year', fontsize=12, color='white')
    plt.legend(loc='upper left', frameon=True, facecolor='#34495E', labelcolor='white')
    
    plt.xticks(color='white')
    plt.yticks(color='white')
    
    # Dark background tweaks
    plt.gca().set_facecolor('#2C3E50')
    plt.gcf().set_facecolor('#2C3E50')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'liquidity_bathtub.png'), dpi=300, bbox_inches='tight')
    print("Saved liquidity_bathtub.png")
    plt.close()

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Fetch Historical
    df_hist = fetch_historical_data()
    
    if df_hist is not None and not df_hist.empty:
        print("Historical Data Stats:")
        print(df_hist.describe())
        print(df_hist.tail())
        
        # 2. Generate Scenario
        last_row = df_hist.iloc[-1]
        df_scenario = generate_2025_scenario(last_row)
        
        # 3. Stitch
        df_final = pd.concat([df_hist, df_scenario])
        print("Final Data Stats:")
        print(df_final.info())
        
        # 4. Visualize
        try:
            plot_twin_peaks(df_final)
            plot_liquidity_bathtub(df_final)
            print("Done.")
        except Exception as e:
            print(f"Error during plotting: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Failed to generate visualizations due to data fetch error.")
