import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
from datetime import datetime, timedelta

def simulate_data():
    print("Simulating data (The Narrative Engine)...")
    
    # Date Range: Jan 1, 2024 to Dec 31, 2025
    dates = pd.date_range(start='2024-01-01', end='2025-12-31', freq='D')
    df = pd.DataFrame(index=dates)
    
    # Initialize columns with Baseline values
    # Baseline (Jan 2024 - Aug 2025)
    # TGA: ~$400B
    # RRP: ~$500B
    # SOFR Spread: -5 bps
    # SRF: 0
    
    df['TGA'] = 400.0
    df['RRP'] = 500.0
    df['Spread'] = -5.0
    df['SRF'] = 0.0
    
    # The Shock (Sept - Nov 2025)
    # TGA: Spike from 400 to 1200 (Sept 1 - Nov 30)
    shock_start = pd.Timestamp('2025-09-01')
    shock_end = pd.Timestamp('2025-11-30')
    
    mask_shock = (df.index >= shock_start) & (df.index <= shock_end)
    days_shock = mask_shock.sum()
    
    # Linear interpolation for TGA and RRP
    df.loc[mask_shock, 'TGA'] = np.linspace(400, 1200, days_shock)
    df.loc[mask_shock, 'RRP'] = np.linspace(500, 0, days_shock)
    
    # Post-shock (Dec 2025): Hold values constant
    df.loc[df.index > shock_end, 'TGA'] = 1200.0
    df.loc[df.index > shock_end, 'RRP'] = 0.0
    
    # SOFR Spread: Flat at -5 until Oct 15, then exponential spike to +35 by Nov 15
    spread_spike_start = pd.Timestamp('2025-10-15')
    spread_spike_end = pd.Timestamp('2025-11-15')
    
    mask_spread = (df.index >= spread_spike_start) & (df.index <= spread_spike_end)
    days_spread = mask_spread.sum()
    
    # Exponential spike
    # y = a * e^(bx) + c
    # We want start at -5, end at 35.
    # Let's use a simple power or just manually construct an exponential-like curve
    # Normalized time t from 0 to 1
    t = np.linspace(0, 1, days_spread)
    # Spike: -5 + 40 * t^3 (cubic spike looks exponential-ish)
    df.loc[mask_spread, 'Spread'] = -5 + 40 * (t**3)
    
    # Hold spread high after Nov 15
    df.loc[df.index > spread_spike_end, 'Spread'] = 35.0
    
    # SRF Usage: 0 until Oct 30, massive $50B spike on Oct 31
    srf_spike_date = pd.Timestamp('2025-10-31')
    df.loc[srf_spike_date, 'SRF'] = 50.0
    
    # Net Liquidity: Fed Balance Sheet ($7T constant) - TGA - RRP
    # TGA and RRP are in Billions. Fed BS is 7 Trillion = 7000 Billion.
    fed_bs = 7000.0
    df['Net_Liquidity'] = fed_bs - df['TGA'] - df['RRP']
    
    return df

def plot_dashboard(df):
    print("Generating publication-grade dashboard...")
    
    # Design System
    bg_color = '#1c1c1c'
    text_color = 'white'
    color_safe = '#00ff9d' # Teal/Greenish
    color_safe_fill = '#00d4ff' # Cyan
    color_danger = '#ff0000' # Red
    color_danger_fill = '#ff6b6b' # Salmon
    
    plt.style.use('dark_background')
    plt.rcParams['figure.facecolor'] = bg_color
    plt.rcParams['axes.facecolor'] = bg_color
    plt.rcParams['axes.edgecolor'] = '#444444'
    plt.rcParams['grid.color'] = '#444444'
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['text.color'] = text_color
    plt.rcParams['axes.labelcolor'] = text_color
    plt.rcParams['xtick.color'] = text_color
    plt.rcParams['ytick.color'] = text_color
    plt.rcParams['font.family'] = 'sans-serif'
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Scenario: November 2025 Liquidity Shock', fontsize=24, fontweight='bold', color=text_color, y=0.98)
    
    # Panel 1: The Tide (Net Liquidity)
    ax1 = axes[0, 0]
    # Gradient fill workaround: fill_between with alpha or just solid color
    # Matplotlib doesn't do gradients easily in fill_between without tricks.
    # We'll use a solid fill with the requested color.
    ax1.fill_between(df.index, df['Net_Liquidity'], color=color_safe_fill, alpha=0.3)
    ax1.plot(df.index, df['Net_Liquidity'], color=color_safe, linewidth=2)
    ax1.set_title("The Tide: Net Liquidity ($B)", fontsize=16, fontweight='bold', color=text_color)
    ax1.grid(True)
    
    # Annotation: "Liquidity Crunch" pointing to Nov 2025
    crunch_date = pd.Timestamp('2025-11-15')
    crunch_val = df.loc[crunch_date, 'Net_Liquidity']
    ax1.annotate('Liquidity Crunch', 
                 xy=(crunch_date, crunch_val), 
                 xytext=(crunch_date - timedelta(days=120), crunch_val - 500),
                 arrowprops=dict(facecolor='white', shrink=0.05, width=2, headwidth=8),
                 fontsize=12, fontweight='bold', color='white')

    # Panel 2: The Drain (TGA vs RRP)
    ax2 = axes[0, 1]
    # RRP: Filled Blue Area (Back layer)
    ax2.fill_between(df.index, df['RRP'], color='#0077be', alpha=0.4, label='RRP (Buffer)')
    # TGA: Thick Red Line (Front layer)
    ax2.plot(df.index, df['TGA'], color=color_danger, linewidth=3, label='TGA (Drain)')
    ax2.set_title("The Drain: TGA vs RRP ($B)", fontsize=16, fontweight='bold', color=text_color)
    ax2.legend(loc='upper left', frameon=False)
    ax2.grid(True)
    
    # Annotation: "The Crossover Event"
    # Find intersection roughly
    # TGA starts 400, goes to 1200. RRP starts 500, goes to 0.
    # They cross when TGA = RRP.
    # 400 + (800/90)*d = 500 - (500/90)*d  (approx linear algebra)
    # Actually let's just find the index where diff is min
    diff = (df['TGA'] - df['RRP']).abs()
    crossover_date = diff[diff.index >= pd.Timestamp('2025-09-01')].idxmin()
    crossover_val = df.loc[crossover_date, 'TGA']
    
    ax2.annotate('The Crossover Event', 
                 xy=(crossover_date, crossover_val), 
                 xytext=(crossover_date - timedelta(days=150), crossover_val + 400),
                 arrowprops=dict(facecolor='white', shrink=0.05, width=2, headwidth=8),
                 fontsize=12, fontweight='bold', color='white')

    # Panel 3: The Signal (SOFR Spread)
    ax3 = axes[1, 0]
    # Color line based on value (Green < 0, Red > 0)
    # We can plot two lines or use a collection. Simple way: plot all green, then overlay red where > 0
    ax3.plot(df.index, df['Spread'], color=color_safe, linewidth=2)
    # Overlay red part
    mask_pos = df['Spread'] > 0
    # Need to handle the transition point carefully or just plot points
    # For a clean line, we can mask the dataframe
    df_pos = df.copy()
    df_pos.loc[~mask_pos, 'Spread'] = np.nan
    ax3.plot(df_pos.index, df_pos['Spread'], color=color_danger, linewidth=2)
    
    # Fill area under curve red when positive
    ax3.fill_between(df.index, df['Spread'], 0, where=(df['Spread'] > 0), color=color_danger_fill, alpha=0.5, interpolate=True)
    
    ax3.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax3.set_title("The Signal: SOFR - IORB Spread (bps)", fontsize=16, fontweight='bold', color=text_color)
    ax3.grid(True)
    
    # Annotation: "+32bps Break" pointing to peak
    peak_date = df['Spread'].idxmax()
    peak_val = df.loc[peak_date, 'Spread']
    ax3.annotate('+35bps Break', 
                 xy=(peak_date, peak_val), 
                 xytext=(peak_date - timedelta(days=120), peak_val),
                 arrowprops=dict(facecolor='white', shrink=0.05, width=2, headwidth=8),
                 fontsize=12, fontweight='bold', color='white')

    # Panel 4: The Panic (SRF Volume)
    ax4 = axes[1, 1]
    # Bar chart, invisible unless > 0
    # Filter for non-zero
    df_srf = df[df['SRF'] > 0]
    # Plot all as invisible first to set scale? No, just plot the spike.
    # But we want the full timeline.
    # Plotting bar with width=2 days to make it visible on a 2 year chart
    ax4.bar(df.index, df['SRF'], color=color_danger, width=2.0)
    
    # Ensure y-axis starts at 0
    ax4.set_ylim(bottom=0, top=60)
    
    ax4.set_title("The Panic: SRF Volume ($B)", fontsize=16, fontweight='bold', color=text_color)
    ax4.grid(True)
    
    # Annotation: "Nov 1st: The Margin Call"
    spike_date = pd.Timestamp('2025-10-31')
    spike_val = 50.0
    ax4.annotate('Nov 1st: The Margin Call', 
                 xy=(spike_date, spike_val), 
                 xytext=(spike_date - timedelta(days=180), spike_val),
                 arrowprops=dict(facecolor='white', shrink=0.05, width=2, headwidth=8),
                 fontsize=12, fontweight='bold', color='white')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    output_file = "liquidity_shock_dashboard.png"
    plt.savefig(output_file, dpi=150)
    print(f"Dashboard saved to {output_file}")

def main():
    df = simulate_data()
    plot_dashboard(df)

if __name__ == "__main__":
    main()
