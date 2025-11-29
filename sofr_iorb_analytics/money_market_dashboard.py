import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates

def fetch_data():
    print("Fetching data from FRED...")
    
    # URLs for FRED data
    urls = {
        'WALCL': "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WALCL",       # Fed Balance Sheet (Weekly)
        'WTREGEN': "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WTREGEN",   # TGA (Weekly)
        'RRPONTSYD': "https://fred.stlouisfed.org/graph/fredgraph.csv?id=RRPONTSYD", # RRP (Daily)
        'SOFR': "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR",         # SOFR (Daily)
        'IORB': "https://fred.stlouisfed.org/graph/fredgraph.csv?id=IORB",         # IORB (Daily)
        'RPONTSYD': "https://fred.stlouisfed.org/graph/fredgraph.csv?id=RPONTSYD"  # Repo Volume (Daily)
    }

    data = {}
    try:
        for name, url in urls.items():
            print(f"Fetching {name}...")
            # Use index_col=0 and parse_dates=True to handle dates automatically
            df = pd.read_csv(url, index_col=0, parse_dates=True)
            data[name] = df
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

    return data

def process_data(data):
    print("Processing data...")
    
    start_date = '2021-01-01'
    
    # Process each series
    processed_data = {}
    
    # Weekly series: Resample to Daily and Forward Fill
    for name in ['WALCL', 'WTREGEN']:
        df = data[name]
        df = df[df.index >= start_date]
        df = df.resample('D').ffill()
        processed_data[name] = df

    # Daily series: Just filter by date
    for name in ['RRPONTSYD', 'SOFR', 'IORB', 'RPONTSYD']:
        df = data[name]
        df = df[df.index >= start_date]
        processed_data[name] = df

    # Merge all into one DataFrame
    # Start with SOFR as the anchor for business days
    df_merged = processed_data['SOFR'].copy()
    df_merged.columns = ['SOFR']
    
    for name, df in processed_data.items():
        if name != 'SOFR':
            # Join using outer to keep all days, then we might need to fill
            # But let's use left join on SOFR index to keep business days mostly?
            # Actually, liquidity data (WALCL) exists on weekends if we ffill, but markets are closed.
            # Let's use outer join to capture everything and then decide.
            df_merged = df_merged.join(df, how='outer')
            # Rename column to match key
            df_merged = df_merged.rename(columns={df.columns[0]: name})

    # Fill NaNs for RRP and Repo Volume with 0
    df_merged['RRPONTSYD'] = df_merged['RRPONTSYD'].fillna(0)
    df_merged['RPONTSYD'] = df_merged['RPONTSYD'].fillna(0)
    
    # Forward fill weekly data again in the merged df to ensure no gaps after merge
    df_merged['WALCL'] = df_merged['WALCL'].ffill()
    df_merged['WTREGEN'] = df_merged['WTREGEN'].ffill()
    
    # Drop rows where we still have critical missing data (like rates if we want to plot spread)
    # But for liquidity charts, we might want to keep weekends? 
    # Let's drop rows where SOFR is missing for the Spread chart, but maybe keep others?
    # For simplicity, let's just ffill everything for visualization purposes, 
    # or dropna. Given it's a dashboard, gaps look bad.
    df_merged = df_merged.ffill()

    # Calculations
    # Net Liquidity: WALCL - (WTREGEN + RRPONTSYD)
    # Convert to Trillions for easier reading? WALCL is in Millions usually.
    # Let's check units. 
    # WALCL: Millions of Dollars
    # WTREGEN: Billions of Dollars (Wait, need to check FRED units)
    # RRPONTSYD: Billions of Dollars
    
    # Let's standardize to Billions.
    # WALCL is usually Millions. So / 1000 -> Billions.
    df_merged['WALCL_B'] = df_merged['WALCL'] / 1000
    # WTREGEN is usually Millions (based on value ~900k). So / 1000 -> Billions.
    df_merged['WTREGEN_B'] = df_merged['WTREGEN'] / 1000
    # RRPONTSYD is usually Billions.
    df_merged['RRPONTSYD_B'] = df_merged['RRPONTSYD']
    
    df_merged['Net_Liquidity'] = df_merged['WALCL_B'] - (df_merged['WTREGEN_B'] + df_merged['RRPONTSYD_B'])
    
    # Spread: (SOFR - IORB) * 100
    df_merged['Spread'] = (df_merged['SOFR'] - df_merged['IORB']) * 100
    
    # Repo Volume in Billions
    df_merged['Repo_Volume_B'] = df_merged['RPONTSYD'] # Usually Billions
    
    return df_merged

def plot_dashboard(df):
    print("Generating dashboard...")
    
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Money Market Dashboard', fontsize=20, fontweight='bold', color='white')
    
    # Top Left: Net Liquidity (The Tide)
    ax1 = axes[0, 0]
    ax1.fill_between(df.index, df['Net_Liquidity'], color='green', alpha=0.6)
    ax1.plot(df.index, df['Net_Liquidity'], color='lightgreen', linewidth=1)
    ax1.set_title("Fed Net Liquidity (The Tide) [$B]", fontsize=14, color='white')
    ax1.grid(True, alpha=0.3)
    
    # Top Right: Liquidity Drains (TGA vs RRP)
    ax2 = axes[0, 1]
    ax2.plot(df.index, df['WTREGEN_B'], color='red', label='TGA', linewidth=1.5)
    ax2.fill_between(df.index, df['RRPONTSYD_B'], color='blue', alpha=0.5, label='RRP Buffer')
    ax2.set_title("Liquidity Drains: TGA (Red) vs RRP Buffer (Blue) [$B]", fontsize=14, color='white')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Bottom Left: The Stress (Spread)
    ax3 = axes[1, 0]
    ax3.plot(df.index, df['Spread'], color='white', linewidth=1)
    ax3.fill_between(df.index, df['Spread'], 0, where=(df['Spread'] > 0), color='red', alpha=0.5, interpolate=True)
    ax3.fill_between(df.index, df['Spread'], 0, where=(df['Spread'] <= 0), color='green', alpha=0.5, interpolate=True)
    ax3.axhline(0, color='gray', linestyle='--')
    ax3.set_title("The Plumbing Check: SOFR - IORB Spread [bps]", fontsize=14, color='white')
    ax3.grid(True, alpha=0.3)
    
    # Bottom Right: The Panic (Repo Volume)
    ax4 = axes[1, 1]
    # Filter for positive volume to avoid cluttering with 0s if using bar
    # Bar chart with many days can be slow/cluttered. Using step or bar with width.
    # Let's use bar but maybe thin? Or just plot line/area if dense.
    # User requested Bar.
    ax4.bar(df.index, df['Repo_Volume_B'], color='red', width=1.0)
    ax4.set_title("Emergency Repo Usage (SRF/Open Market) [$B]", fontsize=14, color='white')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    output_file = "money_market_dashboard.png"
    plt.savefig(output_file, dpi=300)
    print(f"Dashboard saved to {output_file}")

def print_status_report(df):
    print("\n" + "="*30)
    print(" PLUMBING STATUS REPORT")
    print("="*30)
    
    latest = df.iloc[-1]
    date = df.index[-1].date()
    
    print(f"Date: {date}")
    print(f"Net Liquidity:   ${latest['Net_Liquidity']:,.2f} B")
    print(f"TGA Balance:     ${latest['WTREGEN_B']:,.2f} B")
    print(f"RRP Balance:     ${latest['RRPONTSYD_B']:,.2f} B")
    print(f"SOFR-IORB Sprd:  {latest['Spread']:.2f} bps")
    print(f"Repo Volume:     ${latest['Repo_Volume_B']:,.2f} B")
    print("="*30 + "\n")

def main():
    data = fetch_data()
    if data:
        df = process_data(data)
        plot_dashboard(df)
        print_status_report(df)

if __name__ == "__main__":
    main()
