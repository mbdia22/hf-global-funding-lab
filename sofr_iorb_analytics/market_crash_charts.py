import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
from datetime import datetime, timedelta
import os
import ssl

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# Disable SSL verification for FRED
ssl._create_default_https_context = ssl._create_unverified_context

sns.set_style("darkgrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Roboto', 'DejaVu Sans']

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
        'IOER': 'IOER', # Backfill for IORB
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
            temp_df.columns = [name]
            
            # Handle '.' as NaN
            temp_df[name] = pd.to_numeric(temp_df[name], errors='coerce')
            
            # Merge
            df_merged = df_merged.join(temp_df, how='left')
            
        # Backfill IORB with IOER
        df_merged['IORB'] = df_merged['IORB'].fillna(df_merged['IOER'])
        df_merged = df_merged.drop(columns=['IOER'])
        
        # Interpolate TGA and Reserves linearly
        df_merged['TGA'] = df_merged['TGA'].interpolate(method='linear')
        df_merged['Reserves'] = df_merged['Reserves'].interpolate(method='linear')
        
        # Forward fill the rest
        df_merged = df_merged.ffill()
        
        # Drop rows before 2019
        df_merged = df_merged[df_merged.index >= start_date]
        
        # Calculate Spread
        df_merged['Spread'] = (df_merged['SOFR'] - df_merged['IORB']) * 100 # in bps
        
        return df_merged
        
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

def generate_2025_forensic_data(last_historical_row):
    """
    Part B: The "Nov 2025" Forensic Data (Jan 1, 2025 – Nov 29, 2025)
    """
    print("Generating 2025 Forensic Data...")
    
    end_date = datetime(2025, 11, 29)
    dates = pd.date_range(start='2025-01-01', end=end_date, freq='D')
    df_2025 = pd.DataFrame(index=dates)
    n = len(dates)
    
    # Anchors from last historical point
    start_tga = last_historical_row['TGA'] if not pd.isna(last_historical_row['TGA']) else 700
    start_rrp = last_historical_row['RRP'] if not pd.isna(last_historical_row['RRP']) else 500
    start_reserves = last_historical_row['Reserves'] if not pd.isna(last_historical_row['Reserves']) else 3000
    start_iorb = last_historical_row['IORB'] if not pd.isna(last_historical_row['IORB']) else 4.9
    
    # Key Dates
    oct_peak_date = datetime(2025, 10, 15) # Mid Oct for TGA peak
    oct_31_date = datetime(2025, 10, 31)
    
    oct_peak_idx = df_2025.index.get_loc(oct_peak_date)
    oct_31_idx = df_2025.index.get_loc(oct_31_date)
    
    # 1. TGA: Ramps to $1.0T (Oct peak)
    # Then maybe stabilizes or slight dip? "Ramps to $1.0T (Oct peak)"
    tga_series = np.linspace(start_tga, 1000, oct_peak_idx + 1)
    # Post peak behavior: let's keep it high/stable
    tga_post = np.linspace(1000, 950, n - (oct_peak_idx + 1))
    df_2025['TGA'] = np.concatenate([tga_series, tga_post])
    
    # 2. RRP: Drains to $22B (Oct 31)
    rrp_series = np.linspace(start_rrp, 22, oct_31_idx + 1)
    # Post Oct 31: stays low/zero
    rrp_post = np.linspace(22, 5, n - (oct_31_idx + 1))
    df_2025['RRP'] = np.concatenate([rrp_series, rrp_post])
    df_2025['RRP'] = df_2025['RRP'].clip(lower=0)
    
    # 3. Reserves: Derived (Liquidity Bathtub logic)
    # Assume total liquidity roughly constant or slightly draining
    total_liq = start_reserves + start_rrp + start_tga
    df_2025['Reserves'] = total_liq - df_2025['TGA'] - df_2025['RRP']
    
    # 4. Spread (SOFR - IORB): Spikes to +35bps (Oct 31), remains elevated
    spread_series = np.full(n, -5.0) # Start abundant
    
    # Ramp up starting Sept 1
    sept_1_idx = df_2025.index.get_loc('2025-09-01')
    
    # Sept 1 to Oct 31: Ramp from -5 to +35
    ramp_len = oct_31_idx - sept_1_idx
    spread_series[sept_1_idx:oct_31_idx] = np.linspace(-5, 35, ramp_len)
    spread_series[oct_31_idx] = 35.0
    
    # Nov: Remains elevated (35 -> 30)
    spread_series[oct_31_idx+1:] = np.linspace(35, 30, n - (oct_31_idx + 1))
    
    df_2025['Spread'] = spread_series
    
    # 5. IORB & SOFR
    # IORB flat
    df_2025['IORB'] = start_iorb
    df_2025['SOFR'] = df_2025['IORB'] + (df_2025['Spread'] / 100.0)
    
    # 6. 10Y Yield: Trends down to 4.5% (Nov)
    # Assume start at 4.8%
    start_10y = 4.8
    end_10y = 4.5
    df_2025['10Y'] = np.linspace(start_10y, end_10y, n)
    # Add some noise
    df_2025['10Y'] += np.random.normal(0, 0.02, n)
    
    # 7. Hedge Fund Exposure (12 / VIX)
    # Collapsing from ~90% to ~40% as Spread spikes
    # Inverse to Spread roughly
    # Start 90%
    # Oct 31 (Spread Peak) -> 40%
    exposure_series = np.linspace(90, 90, sept_1_idx) # Stable until stress
    exposure_crash = np.linspace(90, 40, oct_31_idx - sept_1_idx)
    exposure_post = np.linspace(40, 35, n - oct_31_idx)
    
    df_2025['Exposure'] = np.concatenate([exposure_series, exposure_crash, exposure_post])
    
    return df_2025

# -----------------------------------------------------------------------------
# 2. Visualizations
# -----------------------------------------------------------------------------

def plot_chart_a_twin_peaks(df):
    """
    Chart A: "The Twin Peaks" (Structural Scarcity)
    Timeline: 2019 – Nov 2025.
    Plot: Daily Spread (SOFR - IORB).
    """
    print("Generating Chart A: Twin Peaks...")
    plt.figure(figsize=(12, 6))
    
    # Plot Spread
    sns.lineplot(data=df, x=df.index, y='Spread', color='#E74C3C', linewidth=1.5)
    
    # Zero line
    plt.axhline(0, color='white', linestyle='-', linewidth=0.8, alpha=0.5)
    
    # Annotate Sept 2019
    subset_2019 = df['2019-09-01':'2019-09-30']
    if not subset_2019.empty:
        peak_2019_date = subset_2019['Spread'].idxmax()
        peak_2019_val = subset_2019['Spread'].max()
        if not pd.isna(peak_2019_val):
            plt.annotate('Repo Crisis\n(Sept 2019)', 
                         xy=(peak_2019_date, peak_2019_val), 
                         xytext=(peak_2019_date, peak_2019_val + 50),
                         arrowprops=dict(facecolor='white', shrink=0.05),
                         color='white', ha='center', fontsize=10, fontweight='bold')

    # Annotate Oct 2025
    subset_2025 = df['2025-10-01':'2025-11-29']
    if not subset_2025.empty:
        peak_2025_date = subset_2025['Spread'].idxmax()
        peak_2025_val = subset_2025['Spread'].max()
        if not pd.isna(peak_2025_val):
            plt.annotate('Liquidity Shock\n(Oct/Nov 2025)', 
                         xy=(peak_2025_date, peak_2025_val), 
                         xytext=(peak_2025_date, peak_2025_val + 50),
                         arrowprops=dict(facecolor='white', shrink=0.05),
                         color='white', ha='center', fontsize=10, fontweight='bold')

    # Main Annotation
    plt.text(df.index[len(df)//2], df['Spread'].max() + 20, "Structural History Repeating", 
             color='white', ha='center', fontsize=14, style='italic', backgroundcolor='#2C3E50')

    plt.title('The Twin Peaks: Structural Scarcity (2019 vs 2025)', fontsize=14, color='white', pad=20)
    plt.ylabel('Spread (SOFR - IORB) (bps)', fontsize=12, color='white')
    plt.xlabel('Year', fontsize=12, color='white')
    
    # Styling
    plt.xticks(color='white')
    plt.yticks(color='white')
    plt.gca().set_facecolor('#2C3E50')
    plt.gcf().set_facecolor('#2C3E50')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'twin_peaks_spread.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_chart_b_bathtub(df):
    """
    Chart B: "The Liquidity Squeeze" (Fixed Bathtub)
    Timeline: 2021 – Nov 2025.
    Layer 1 (Bottom, Blue): Bank Reserves.
    Layer 2 (Top, Green): Reverse Repo.
    Overlay (Red Line): TGA Balance.
    """
    print("Generating Chart B: Liquidity Bathtub...")
    df_subset = df['2021-01-01':]
    
    plt.figure(figsize=(12, 6))
    
    # Stacked Area
    plt.stackplot(df_subset.index, 
                  df_subset['Reserves'], 
                  df_subset['RRP'], 
                  labels=['Bank Reserves', 'Reverse Repo (RRP)'],
                  colors=['#2980B9', '#27AE60'], alpha=0.9)
    
    # Overlay TGA
    # TGA is usually smaller, so plotting it on same axis might be misleading if it's meant to be "The Drain"
    # But request says "Overlay (Red Line): TGA Balance".
    plt.plot(df_subset.index, df_subset['TGA'], color='#E74C3C', linewidth=2.5, label='TGA (The Drain)')
    
    plt.title('The Liquidity Squeeze: Reserves Exposed', fontsize=14, color='white', pad=20)
    plt.ylabel('Billions ($)', fontsize=12, color='white')
    plt.legend(loc='upper left', frameon=True, facecolor='#34495E', labelcolor='white')
    
    # Styling
    plt.xticks(color='white')
    plt.yticks(color='white')
    plt.gca().set_facecolor('#2C3E50')
    plt.gcf().set_facecolor('#2C3E50')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'liquidity_bathtub.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_chart_c_basis_trade(df_2025):
    """
    Chart C: "The Basis Trade Blowup" (2025 YTD)
    Timeline: Jan 1, 2025 – Nov 29, 2025.
    Plot: 10Y Treasury Yield (Green) vs. Repo Cost (Red).
    Highlight: Shade where Repo > Yield.
    """
    print("Generating Chart C: Basis Trade Blowup...")
    plt.figure(figsize=(12, 6))
    
    # Plot Lines
    plt.plot(df_2025.index, df_2025['10Y'], color='#2ECC71', linewidth=2, label='10Y Treasury Yield')
    plt.plot(df_2025.index, df_2025['SOFR'], color='#E74C3C', linewidth=2, label='Repo Rate (SOFR)')
    
    # Fill between
    plt.fill_between(df_2025.index, 
                     df_2025['10Y'], 
                     df_2025['SOFR'], 
                     where=(df_2025['SOFR'] > df_2025['10Y']),
                     color='#E74C3C', alpha=0.3, interpolate=True, label='Negative Carry (Blowup)')
    
    # Annotation
    # Find middle of the blowup zone (Nov)
    nov_idx = df_2025.index[df_2025.index.month == 11][10] # Approx mid Nov
    plt.annotate('Inversion:\nTrade Blows Up', 
                 xy=(nov_idx, df_2025.loc[nov_idx, 'SOFR']),
                 xytext=(nov_idx - timedelta(days=60), df_2025.loc[nov_idx, 'SOFR'] + 0.5),
                 arrowprops=dict(facecolor='white', shrink=0.05),
                 color='white', ha='center', fontsize=12, fontweight='bold')

    plt.title('The Basis Trade Blowup (2025 YTD)', fontsize=14, color='white', pad=20)
    plt.ylabel('Rate (%)', fontsize=12, color='white')
    plt.legend(loc='lower left', frameon=True, facecolor='#34495E', labelcolor='white')
    
    # Styling
    plt.xticks(color='white')
    plt.yticks(color='white')
    plt.gca().set_facecolor('#2C3E50')
    plt.gcf().set_facecolor('#2C3E50')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'basis_trade.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_chart_d_vol_vortex(df_2025):
    """
    Chart D: "The Volatility Vortex" (2025 YTD)
    Timeline: Jan 1, 2025 – Nov 29, 2025.
    Dual Axis:
    Left (Red Line): SOFR Spread.
    Right (Blue Area): Hedge Fund Equity Exposure.
    """
    print("Generating Chart D: Volatility Vortex...")
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Left Axis: Spread (Red Line)
    color = '#E74C3C'
    ax1.set_xlabel('Date', color='white', fontsize=12)
    ax1.set_ylabel('SOFR Spread (bps)', color=color, fontsize=12)
    ax1.plot(df_2025.index, df_2025['Spread'], color=color, linewidth=2.5)
    ax1.tick_params(axis='y', labelcolor=color, colors='white')
    ax1.tick_params(axis='x', colors='white')
    
    # Right Axis: Exposure (Blue Area)
    ax2 = ax1.twinx()
    color = '#3498DB'
    ax2.set_ylabel('HF Equity Exposure (%)', color=color, fontsize=12)
    ax2.fill_between(df_2025.index, df_2025['Exposure'], color=color, alpha=0.3)
    ax2.tick_params(axis='y', labelcolor=color, colors='white')
    
    # Styling
    plt.title('The Volatility Vortex: Spread Spike vs. De-leveraging', fontsize=14, color='white', pad=20)
    ax1.set_facecolor('#2C3E50')
    fig.patch.set_facecolor('#2C3E50')
    
    # Grid
    ax1.grid(True, alpha=0.3)
    ax2.grid(False) # Turn off second grid to avoid clutter
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'vol_vortex.png'), dpi=300, bbox_inches='tight')
    plt.close()

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Fetch Historical
    df_hist = fetch_historical_data()
    
    if df_hist is not None and not df_hist.empty:
        # 2. Generate Forensic Data
        last_row = df_hist.iloc[-1]
        df_2025 = generate_2025_forensic_data(last_row)
        
        # 3. Stitch for Long-Term Charts
        df_full = pd.concat([df_hist, df_2025])
        
        # 4. Generate Charts
        try:
            plot_chart_a_twin_peaks(df_full)
            plot_chart_b_bathtub(df_full)
            plot_chart_c_basis_trade(df_2025)
            plot_chart_d_vol_vortex(df_2025)
            print("All charts generated successfully.")
        except Exception as e:
            print(f"Error during plotting: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Failed to fetch historical data. Cannot proceed.")
