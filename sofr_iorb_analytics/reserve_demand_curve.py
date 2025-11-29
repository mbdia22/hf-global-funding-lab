import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates

def fetch_and_process_data():
    print("Fetching data from FRED...")
    
    # URLs for FRED data
    url_reserves = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=TOTRESNS"
    url_iorb = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=IORB"
    url_ioer = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=IOER"
    url_sofr = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR"

    # Read CSVs
    # Parse dates and set index for easier resampling/merging
    try:
        df_reserves = pd.read_csv(url_reserves, index_col=0, parse_dates=True)
        df_iorb = pd.read_csv(url_iorb, index_col=0, parse_dates=True)
        df_ioer = pd.read_csv(url_ioer, index_col=0, parse_dates=True)
        df_sofr = pd.read_csv(url_sofr, index_col=0, parse_dates=True)
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

    print("Data fetched. Wrangling...")

    # Filter data from 2015-01-01
    start_date = '2015-01-01'
    df_reserves = df_reserves[df_reserves.index >= start_date]
    df_iorb = df_iorb[df_iorb.index >= start_date]
    df_ioer = df_ioer[df_ioer.index >= start_date]
    df_sofr = df_sofr[df_sofr.index >= start_date]

    # Resample Reserves to Daily (Forward Fill)
    # TOTRESNS is weekly, ending on Wednesday usually. We want to forward fill to the next days.
    df_reserves_daily = df_reserves.resample('D').ffill()

    # Merge all series
    # We use an inner join or outer? 
    # We need days where we have rates. Rates are daily. Reserves are now daily.
    # Let's join on the rates index (business days usually)
    
    # First merge rates to handle the floor rate logic
    df_rates = df_sofr.join(df_iorb, how='outer').join(df_ioer, how='outer')
    
    # Create Floor Rate: Use IORB if available, else IOER
    df_rates['Floor_Rate'] = df_rates['IORB'].fillna(df_rates['IOER'])
    
    # Now merge with reserves
    df_merged = df_rates.join(df_reserves_daily, how='inner')
    
    # Rename columns for clarity (IORB and IOER are already there, but we mainly care about Floor_Rate)
    # df_merged columns will be SOFR, IORB, IOER, Floor_Rate, TOTRESNS
    df_merged = df_merged.rename(columns={'TOTRESNS': 'Reserves'})

    # Calculate Spread (bps)
    df_merged['Spread'] = (df_merged['SOFR'] - df_merged['Floor_Rate']) * 100

    # Convert Reserves to Trillions
    df_merged['Reserves_Trillions'] = df_merged['Reserves'] / 1000

    # Drop missing values
    df_merged = df_merged.dropna(subset=['Spread', 'Reserves_Trillions'])

    return df_merged

def plot_reserve_demand_curve(df):
    print("Generating visualization...")
    
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 8))

    # Create Scatter Plot
    # Hue by Date to show time progression
    # We need a numeric representation of date for the colormap if we want a continuous gradient
    # Or we can just pass the index if seaborn handles it (it usually does for hue)
    
    points = plt.scatter(
        x=df['Reserves_Trillions'], 
        y=df['Spread'], 
        c=mdates.date2num(df.index), 
        cmap='coolwarm', 
        alpha=0.7,
        edgecolors='w',
        linewidth=0.5,
        s=50
    )

    # Add colorbar
    cbar = plt.colorbar(points)
    cbar.ax.yaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    cbar.set_label('Date')

    # Formatting
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.title("The Reserve Demand Curve: Liquidity vs. Money Market Spreads", fontsize=16, fontweight='bold')
    plt.xlabel("Total Reserves (Trillions of USD)", fontsize=12)
    plt.ylabel("Spread (SOFR - Floor Rate) in bps", fontsize=12)
    
    # Ensure X-axis extends to show 2019 crisis (around 1.4T)
    plt.xlim(left=1.0) # Set a safe lower bound, or let it auto-scale if data is there. 
    # User asked for 1.5T, but 2019 was ~1.4T. Let's ensure we see it.
    # If we set left=1.0 it covers 1.4.
    
    # Annotations
    # Repo Crisis: Sept 2019. Low reserves (~1.4T), High spread.
    # We can find the max spread date
    max_spread_date = df['Spread'].idxmax()
    max_spread_val = df.loc[max_spread_date, 'Spread']
    max_spread_res = df.loc[max_spread_date, 'Reserves_Trillions']
    
    plt.annotate('Repo Crisis (Sept 2019)', 
                 xy=(max_spread_res, max_spread_val), 
                 xytext=(max_spread_res + 0.2, max_spread_val + 10),
                 arrowprops=dict(facecolor='black', shrink=0.05))

    # Current State (Abundant)
    last_date = df.index[-1]
    last_val = df.iloc[-1]['Spread']
    last_res = df.iloc[-1]['Reserves_Trillions']

    plt.annotate('Current (Abundant)', 
                 xy=(last_res, last_val), 
                 xytext=(last_res - 0.5, last_val + 20),
                 arrowprops=dict(facecolor='black', shrink=0.05))

    plt.tight_layout()
    
    # Save plot
    output_file = "reserve_demand_curve.png"
    plt.savefig(output_file, dpi=300)
    print(f"Plot saved to {output_file}")
    
    # Show plot (optional, might not work in headless)
    # plt.show()

def main():
    df = fetch_and_process_data()
    if df is not None and not df.empty:
        plot_reserve_demand_curve(df)
        
        print("\nMost Recent Data Point:")
        print(df.iloc[[-1]][['Reserves_Trillions', 'Spread']])
        print(f"Date: {df.index[-1].date()}")
    else:
        print("No data found or error in processing.")

if __name__ == "__main__":
    main()
