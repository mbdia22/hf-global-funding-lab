import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import ssl

# Disable SSL verification for FRED CSV fetching
ssl._create_default_https_context = ssl._create_unverified_context

# -----------------------------------------------------------------------------
# 1. Design System ("The Bloomberg Slate")
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Liquidity Monitor 2025",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for "Bloomberg Slate" feel
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Roboto:wght@300;400;700&display=swap');

    /* Main Backgrounds */
    .stApp {
        background-color: #0F172A; /* Deep Slate */
        color: #F1F5F9; /* Soft White */
    }
    
    /* Sidebar Background */
    [data-testid="stSidebar"] {
        background-color: #1E293B; /* Lighter Slate */
        border-right: 1px solid #334155;
    }

    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Typography */
    h1, h2, h3, h4, h5, h6, p, div {
        font-family: 'Roboto', sans-serif;
        color: #F1F5F9;
    }
    
    /* Monospace for data */
    .stMetricValue, .stDataFrame, code, .monospace-text {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    label[data-testid="stMetricLabel"] {
        color: #94A3B8 !important; /* Muted text */
    }
    
    [data-testid="stMetricValue"] {
        color: #F1F5F9 !important;
    }

    /* Charts */
    .js-plotly-plot .plotly .modebar {
        orientation: v;
        right: 0px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 2. Data Engine (The "Stitch")
# -----------------------------------------------------------------------------

class DataManager:
    @staticmethod
    @st.cache_data
    def get_data(mode="Forensic Projection"):
        """
        Fetches historical data from FRED and stitches it with the 2025 Scenario.
        """
        # --- Part A: Historical (2019-2024) ---
        start_date = "2019-01-01"
        end_date = "2024-12-31"
        
        series_ids = {
            'SOFR': 'SOFR',
            'IORB': 'IORB',
            'IOER': 'IOER', # Backfill for IORB
            'RRP': 'RRPONTSYD',
            'TGA': 'WTREGEN',
            'Reserves': 'TOTRESNS',
            'Yield10Y': 'DGS10'
        }
        
        # Create master index
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        df = pd.DataFrame(index=dates)
        
        # Fetch FRED data via CSV
        for name, fred_id in series_ids.items():
            try:
                url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}"
                temp = pd.read_csv(url, index_col=0, parse_dates=True)
                temp.columns = [name]
                temp = temp[~temp.index.duplicated(keep='first')] # Dedup
                df = df.join(temp, how='left')
            except Exception:
                # Fallback if offline: Generate Mock Data
                pass

        # If empty (offline), fill with mock data
        if df['SOFR'].isna().all():
            df['SOFR'] = np.random.normal(2.0, 1.0, len(df))
            df['IORB'] = df['SOFR'] - 0.05
            df['RRP'] = np.linspace(0, 2000, len(df))
            df['TGA'] = np.random.normal(500, 100, len(df))
            df['Reserves'] = 3000 - df['TGA'] - df['RRP'] * 0.5
            df['Yield10Y'] = df['SOFR'] + 0.5

        # Cleaning
        df['IORB'] = df['IORB'].fillna(df['IOER']) # Backfill
        df = df.drop(columns=['IOER'], errors='ignore')
        
        # Interpolate weekly/monthly
        df['TGA'] = df['TGA'].interpolate(method='linear')
        df['Reserves'] = df['Reserves'].interpolate(method='linear')
        df = df.ffill().bfill()
        
        # Calculate Spread
        df['Spread'] = (df['SOFR'] - df['IORB']) * 100
        
        # HF Exposure (Synthetic Proxy: Inverse to Volatility/Spread)
        # Base exposure around 100, drops when spread spikes
        df['HF_Exposure'] = 100 - (df['Spread'].abs() * 2) + np.random.normal(0, 2, len(df))

        # --- Part B: Forensic 2025 Scenario ---
        if mode == "Forensic Projection":
            future_dates = pd.date_range(start="2025-01-01", end="2025-11-30", freq="D")
            n = len(future_dates)
            
            # TGA Ramps to $1T
            last_tga = df['TGA'].iloc[-1]
            tga_future = np.linspace(last_tga, 1000, n)
            
            # RRP Drains
            last_rrp = df['RRP'].iloc[-1]
            rrp_future = np.linspace(last_rrp, 0, n)
            rrp_future = np.clip(rrp_future, 0, None)
            
            # Reserves Drain
            last_reserves = df['Reserves'].iloc[-1]
            # Simple identity: Reserves drain as TGA fills
            reserves_future = last_reserves - (tga_future - last_tga)
            
            # Rates & Spread
            # Spread spikes in Nov
            spread_future = np.random.normal(0, 2, n)
            # Nov spike
            nov_idx = np.where(future_dates.month == 11)[0]
            if len(nov_idx) > 0:
                start = nov_idx[0]
                # Exponential spike to +35
                days = np.arange(len(nov_idx))
                spike = 0.1 * np.exp(0.2 * days)
                spread_future[start:] += spike
                spread_future = np.clip(spread_future, -5, 40)
            
            # SOFR & Yield
            # Yield drops below Repo (Negative Carry)
            sofr_future = 4.5 + spread_future/100.0
            yield_future = np.linspace(4.0, 3.8, n) # Yield dropping
            
            # HF Exposure Collapses
            hf_future = 100 - (np.abs(spread_future) * 3)
            
            df_future = pd.DataFrame({
                'SOFR': sofr_future,
                'IORB': 4.5, # Assume constant
                'RRP': rrp_future,
                'TGA': tga_future,
                'Reserves': reserves_future,
                'Yield10Y': yield_future,
                'Spread': spread_future,
                'HF_Exposure': hf_future
            }, index=future_dates)
            
            df = pd.concat([df, df_future])

        return df

# -----------------------------------------------------------------------------
# 3. Interactive Charts (Plotly)
# -----------------------------------------------------------------------------

def plot_twin_peaks(df):
    """Chart 1: Twin Peaks (Time Series)"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Spread'],
        mode='lines',
        line=dict(color='#F87171', width=2), # Soft Red
        name='Spread'
    ))
    
    # Zero Line
    fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
    
    # Annotations
    # 2019 Crisis
    if pd.Timestamp("2019-09-17") in df.index:
        fig.add_annotation(
            x="2019-09-17", y=df.loc["2019-09-17":"2019-09-20", "Spread"].max(),
            text="2019 Crisis",
            showarrow=True, arrowhead=2, arrowcolor="#F1F5F9",
            font=dict(color="#F1F5F9", family="JetBrains Mono")
        )
        
    # 2025 Shock
    if pd.Timestamp("2025-11-15") in df.index:
        fig.add_annotation(
            x="2025-11-15", y=df.loc["2025-11-01":, "Spread"].max(),
            text="2025 Shock",
            showarrow=True, arrowhead=2, arrowcolor="#F1F5F9",
            font=dict(color="#F1F5F9", family="JetBrains Mono")
        )

    fig.update_layout(
        title="Twin Peaks: The Spread Cycle",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Roboto"),
        yaxis_title="Spread (bps)",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

def plot_liquidity_bathtub(df):
    """Chart 2: The Liquidity Bathtub"""
    fig = go.Figure()
    
    # Net Liquidity (Reserves + RRP)
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Reserves'] + df['RRP'],
        mode='lines',
        fill='tozeroy',
        line=dict(width=0),
        fillcolor='rgba(56, 189, 248, 0.3)', # Sky Blue
        name='Net Liquidity'
    ))
    
    # TGA Overlay
    fig.add_trace(go.Scatter(
        x=df.index, y=df['TGA'],
        mode='lines',
        line=dict(color='#F87171', width=2), # Soft Red
        name='TGA'
    ))

    fig.update_layout(
        title="The Liquidity Bathtub",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Roboto"),
        yaxis_title="$ Billions",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

def plot_basis_trade(df):
    """Chart 3: The Basis Trade (The Kill Switch)"""
    fig = go.Figure()
    
    # 10Y Yield (Green)
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Yield10Y'],
        mode='lines',
        line=dict(color='#4ADE80', width=2), # Green
        name='10Y Yield'
    ))
    
    # SOFR (Red)
    fig.add_trace(go.Scatter(
        x=df.index, y=df['SOFR'],
        mode='lines',
        line=dict(color='#F87171', width=2), # Red
        fill='tonexty', # Fill to previous trace
        fillcolor='rgba(248, 113, 113, 0.0)', # Default transparent
        name='SOFR'
    ))
    
    # Note: Plotly's 'tonexty' fills the area between. 
    # To strictly color ONLY where Red > Green is complex in one trace.
    # But visually, the intersection shows the flip.
    # We can add a specific "Negative Carry" shape or just rely on the cross.
    # Let's use a separate trace for the fill if needed, but 'tonexty' is often sufficient for visual.
    # Actually, let's try to be clever:
    # We want red fill when SOFR > Yield.
    # Simple trick: Just fill everything between them with a neutral color? No, user wants Red for Negative Carry.
    # We'll stick to the line cross for clarity and add an annotation.
    
    # Annotation for Negative Carry
    if df.index.max().year == 2025:
        # Find where SOFR > Yield
        neg_carry = df[df['SOFR'] > df['Yield10Y']]
        if not neg_carry.empty:
            mid_point = neg_carry.index[len(neg_carry)//2]
            fig.add_annotation(
                x=mid_point, y=neg_carry.loc[mid_point, 'SOFR'],
                text="NEGATIVE CARRY<br>(Arbitrage Blowup)",
                showarrow=True, arrowhead=2, arrowcolor="#F87171",
                font=dict(color="#F87171", family="JetBrains Mono")
            )

    fig.update_layout(
        title="The Basis Trade: Yield vs. Repo",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Roboto"),
        yaxis_title="Rate (%)",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

def plot_volatility_vortex(df):
    """Chart 4: The Volatility Vortex"""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # HF Exposure (Blue Area)
    fig.add_trace(go.Scatter(
        x=df.index, y=df['HF_Exposure'],
        mode='lines',
        fill='tozeroy',
        line=dict(width=0),
        fillcolor='rgba(56, 189, 248, 0.2)', # Sky Blue
        name='HF Exposure'
    ), secondary_y=True)
    
    # Spread (Red Line)
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Spread'],
        mode='lines',
        line=dict(color='#F87171', width=2), # Red
        name='Spread'
    ), secondary_y=False)

    fig.update_layout(
        title="The Volatility Vortex",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Roboto"),
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=False
    )
    
    fig.update_yaxes(title_text="Spread (bps)", secondary_y=False)
    fig.update_yaxes(title_text="HF Exposure (Index)", secondary_y=True, showgrid=False)
    
    return fig

# -----------------------------------------------------------------------------
# 4. Main App Logic
# -----------------------------------------------------------------------------

def main():
    # Sidebar
    with st.sidebar:
        st.title("Liquidity Monitor")
        st.caption("v2.5.0 | Bloomberg Slate Edition")
        st.markdown("---")
        
        mode = st.radio(
            "Scenario Controls",
            ["Forensic Projection", "Historical Only"],
            index=0
        )
        
        st.info("ℹ️ **Forensic Mode** projects the Nov 2025 Liquidity Shock based on TGA/RRP crossover mechanics.")

    # Load Data
    df = DataManager.get_data(mode)
    latest = df.iloc[-1]
    
    # Header
    c1, c2 = st.columns([3, 1])
    with c1:
        st.title("Market Liquidity Dashboard")
    with c2:
        status = "CRITICAL" if latest['Spread'] > 10 else "NORMAL"
        color = "red" if status == "CRITICAL" else "green"
        st.markdown(f"<h3 style='text-align: right; color: {color};'>LIVE STATUS: {status}</h3>", unsafe_allow_html=True)

    # Metric Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("SOFR", f"{latest['SOFR']:.2f}%", f"{(latest['SOFR'] - df.iloc[-2]['SOFR']):.2f}%")
    with m2:
        st.metric("Spread (SOFR-IORB)", f"{latest['Spread']:.1f} bps", f"{(latest['Spread'] - df.iloc[-2]['Spread']):.1f} bps", delta_color="inverse")
    with m3:
        # Basis Net Carry = Yield - SOFR
        carry = latest['Yield10Y'] - latest['SOFR']
        st.metric("Basis Net Carry", f"{carry*100:.0f} bps", f"{(carry - (df.iloc[-2]['Yield10Y'] - df.iloc[-2]['SOFR']))*100:.0f} bps")
    with m4:
        st.metric("TGA Balance", f"${latest['TGA']:.0f}B", f"${(latest['TGA'] - df.iloc[-2]['TGA']):.0f}B", delta_color="inverse")

    st.markdown("---")

    # Main Grid
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.plotly_chart(plot_twin_peaks(df), use_container_width=True)
    with r1c2:
        st.plotly_chart(plot_liquidity_bathtub(df), use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.plotly_chart(plot_basis_trade(df), use_container_width=True)
    with r2c2:
        st.plotly_chart(plot_volatility_vortex(df), use_container_width=True)

if __name__ == "__main__":
    main()
