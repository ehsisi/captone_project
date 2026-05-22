import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="SMARTSTOCK - Grocery Sales Predictor",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        font-weight: bold;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        transition: all 0.3s ease;
    }
    </style>
""", unsafe_allow_html=True)

# Define feature columns
categorical_features = ['family', 'holiday_type']
numerical_features = ['onpromotion',
                      'lag_1', 'lag_7', 'lag_14', 'lag_28',
                      'lag_7_ratio', 'lag_14_ratio',
                      'rolling_mean_7', 'rolling_std_7',
                      'day_of_week', 'month', 'day_of_year', 'week_of_year',
                      'day_of_month', 'is_weekend', 'is_holiday_week',
                      'family_avg', 'family_std']


@st.cache_resource
def load_model_and_preprocessor():
    model = joblib.load('model_final.joblib')
    return model, None

# ── Helper to add holiday lines to a figure ───────────────────────────────────
def add_holiday_lines(fig, holiday_dates, show_label=True):
    for date in holiday_dates.keys():
        date_str = date.strftime('%Y-%m-%d')
        fig.add_shape(
            type="line",
            x0=date_str, x1=date_str,
            y0=0, y1=1,
            yref="paper",
            line=dict(color="red", dash="dash", width=1.5),
            opacity=0.6
        )
        if show_label:
            fig.add_annotation(
                x=date_str, y=1, yref="paper",
                text="🎉 Holiday", showarrow=False,
                font=dict(color="red", size=11),
                yanchor="bottom"
            )
    return fig

# ── Iterative Forecasting ─────────────────────────────────────────────────────
def generate_forecast_iteratively(history_df, model, n_days, holiday_dates=None):
    history_df = history_df.copy()
    history_df['date'] = pd.to_datetime(history_df['date'])
    last_date = history_df['date'].max()
    
    families = history_df['family'].unique()
    
    family_info = (history_df.groupby('family')
                   .agg(onpromotion=('onpromotion', 'mean'))
                   .reset_index())
    family_info['onpromotion'] = family_info['onpromotion'].round().astype(int)
    
    family_sales_means = history_df.groupby('family')['unit_sales'].mean().to_dict()
    historical_daily_avg = history_df.groupby('date')['unit_sales'].sum().mean()
    
    family_series = {}
    for family in families:
        family_history = history_df[history_df['family'] == family].copy()
        family_history = family_history.sort_values('date')
        family_series[family] = family_history['unit_sales'].tolist()
    
    future_dates = [last_date + timedelta(days=i+1) for i in range(n_days)]
    holiday_dict = {date.strftime('%Y-%m-%d'): 'holiday' for date in holiday_dates} if holiday_dates else {}
    
    all_predictions = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, future_date in enumerate(future_dates):
        date_str = future_date.strftime('%Y-%m-%d')
        holiday_type = holiday_dict.get(date_str, 'work day')
        
        day_predictions = []
        
        for family in families:
            sales_series = family_series[family]
            
            lag_1 = sales_series[-1] if len(sales_series) >= 1 else 0
            lag_7 = sales_series[-7] if len(sales_series) >= 7 else (sales_series[-1] if sales_series else 0)
            lag_14 = sales_series[-14] if len(sales_series) >= 14 else (sales_series[-1] if sales_series else 0)
            lag_28 = sales_series[-28] if len(sales_series) >= 28 else (sales_series[-1] if sales_series else 0)
            
            lag_7_ratio = lag_7 / max(lag_14, 1)
            lag_14_ratio = lag_14 / max(lag_28, 1)
            
            window = sales_series[-7:] if len(sales_series) >= 7 else sales_series
            rolling_mean_7 = np.mean(window) if window else 0
            rolling_std_7 = np.std(window) if len(window) > 1 else 0
            
            family_avg = family_sales_means.get(family, 0)
            family_std = np.std(sales_series) if len(sales_series) > 1 else 0
            
            onpromotion_val = family_info[family_info['family'] == family]['onpromotion'].values[0]
            
            feature_dict = {
                'family': family,
                'holiday_type': holiday_type,
                'onpromotion': onpromotion_val,
                'lag_1': lag_1,
                'lag_7': lag_7,
                'lag_14': lag_14,
                'lag_28': lag_28,
                'lag_7_ratio': lag_7_ratio,
                'lag_14_ratio': lag_14_ratio,
                'rolling_mean_7': rolling_mean_7,
                'rolling_std_7': rolling_std_7,
                'family_avg': family_avg,
                'family_std': family_std,
                'day_of_week': future_date.dayofweek,
                'month': future_date.month,
                'day_of_year': future_date.dayofyear,
                'week_of_year': future_date.isocalendar().week,
                'day_of_month': future_date.day,
                'is_weekend': 1 if future_date.dayofweek >= 5 else 0,
                'is_holiday_week': 1 if holiday_type == 'holiday' else 0
            }
            
            X_pred = pd.DataFrame([feature_dict])
            feature_columns = categorical_features + numerical_features
            X_pred = X_pred[feature_columns]
            
            try:
                prediction = model.predict(X_pred)[0]
                prediction = max(0, prediction)
            except Exception as e:
                st.error(f"Prediction error for {family}: {str(e)}")
                prediction = 0
            
            day_predictions.append({
                'date': future_date,
                'family': family,
                'holiday_type': holiday_type,
                'onpromotion': onpromotion_val,
                'predicted_sales': prediction
            })
            
            family_series[family].append(prediction)
        
        all_predictions.extend(day_predictions)
        progress_bar.progress((i + 1) / n_days)
        status_text.text(f"📊 Forecasting day {i+1}/{n_days}: {future_date.strftime('%Y-%m-%d')}")
    
    progress_bar.empty()
    status_text.empty()
    
    results_df = pd.DataFrame(all_predictions)
    
    predicted_daily_avg = results_df.groupby('date')['predicted_sales'].sum().mean()
    if predicted_daily_avg > historical_daily_avg * 10:
        scaling_factor = historical_daily_avg / predicted_daily_avg
        st.warning(f"⚠️ Predictions were {predicted_daily_avg/historical_daily_avg:.1f}x larger than historical. Scaling applied.")
        results_df['predicted_sales'] = results_df['predicted_sales'] * scaling_factor
        results_df['predicted_sales'] = results_df['predicted_sales'].round(2)
    
    return results_df

# ── Holiday Selection Interface ───────────────────────────────────────────────
def holiday_selector(future_dates):
    st.markdown("### 🎯 Select Holidays for Forecast Period")
    st.markdown("Mark any special dates that might impact sales:")

    holiday_dates = {}
    cols = st.columns(3)

    for idx, date in enumerate(future_dates):
        col_idx = idx % 3
        with cols[col_idx]:
            day_name = date.strftime('%A')
            date_str = date.strftime('%Y-%m-%d')
            is_holiday = st.checkbox(
                f"📅 {date_str} ({day_name})",
                key=f"holiday_{date_str}",
                value=False
            )
            if is_holiday:
                holiday_dates[date] = 'holiday'

    return holiday_dates

# ── Previous 2 Weeks Dashboard ────────────────────────────────────────────────
def show_historical_dashboard(df):
    st.markdown("---")
    st.subheader("📊 Historical Sales Snapshot")
    st.markdown("*Last 14 days of sales data*")

    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    last_date = df['date'].max()
    two_weeks_ago = last_date - timedelta(days=13)
    hist = df[df['date'] >= two_weeks_ago].copy()

    if hist.empty:
        st.warning("Not enough historical data to show the last 2 weeks.")
        return

    daily_total = hist.groupby('date')['unit_sales'].sum()
    prev_week = hist[hist['date'] <= last_date - timedelta(days=7)]
    curr_week = hist[hist['date'] > last_date - timedelta(days=7)]

    total_2w = hist['unit_sales'].sum()
    avg_daily_2w = daily_total.mean()
    peak_day = daily_total.idxmax()
    peak_sales = daily_total.max()

    prev_total = prev_week['unit_sales'].sum()
    curr_total = curr_week['unit_sales'].sum()
    wow_change = ((curr_total - prev_total) / prev_total * 100) if prev_total > 0 else 0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("💰 Total Sales (2 Weeks)", f"{total_2w:,.0f}")
    with col2:
        st.metric("📈 Daily Average", f"{avg_daily_2w:,.0f}")
    with col3:
        st.metric("⚡ Peak Day", f"{peak_sales:,.0f}", help=f"on {peak_day.strftime('%Y-%m-%d')}")
    with col4:
        st.metric("📊 Week-over-Week", f"{wow_change:+.1f}%", delta=f"{wow_change:.1f}%")

    st.caption(f"📅 Data from **{two_weeks_ago.date()}** to **{last_date.date()}** | Peak: **{peak_day.strftime('%Y-%m-%d')}**")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Daily Sales Trend")
        daily_df = daily_total.reset_index()
        daily_df.columns = ['date', 'unit_sales']

        fig_daily = px.bar(
            daily_df, x='date', y='unit_sales',
            title="Daily Total Sales — Last 14 Days",
            labels={'unit_sales': 'Total Unit Sales', 'date': 'Date'},
            color='unit_sales',
            color_continuous_scale='Blues'
        )
        fig_daily.update_layout(coloraxis_showscale=False, showlegend=False)
        st.plotly_chart(fig_daily, use_container_width=True)

    with col2:
        st.markdown("#### Sales by Category")
        family_hist = hist.groupby('family')['unit_sales'].sum().reset_index()
        family_hist = family_hist.sort_values('unit_sales', ascending=False)

        fig_family = px.bar(
            family_hist, x='unit_sales', y='family', orientation='h',
            title="Total Sales by Family — Last 14 Days",
            labels={'unit_sales': 'Total Unit Sales', 'family': 'Product Family'},
            color='unit_sales',
            color_continuous_scale='Teal'
        )
        fig_family.update_layout(coloraxis_showscale=False, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_family, use_container_width=True)

    st.markdown("#### Family Sales Trends")
    family_daily = hist.groupby(['date', 'family'])['unit_sales'].sum().reset_index()

    fig_trend = px.line(
        family_daily, x='date', y='unit_sales', color='family',
        title="Daily Sales per Category",
        markers=True,
        labels={'unit_sales': 'Unit Sales', 'date': 'Date', 'family': 'Product Family'}
    )
    fig_trend.update_traces(line=dict(width=2))
    fig_trend.update_layout(legend_title_text='Family', hovermode='x unified')
    st.plotly_chart(fig_trend, use_container_width=True)

# ── Data Scale Analysis ───────────────────────────────────────────────────────
def analyze_data_scale(history_df):
    st.markdown("### 📊 Data Insights")
    
    daily_totals = history_df.groupby('date')['unit_sales'].sum()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📊 Avg Daily Sales", f"{daily_totals.mean():,.0f}")
    with col2:
        st.metric("🚀 Max Daily Sales", f"{daily_totals.max():,.0f}")
    with col3:
        st.metric("📅 Total (Last 14d)", f"{history_df[history_df['date'] >= history_df['date'].max() - timedelta(days=14)]['unit_sales'].sum():,.0f}")
    
    st.info("💡 **Smart Insight:** Our AI automatically adjusts predictions to match your store's sales patterns. Holidays and promotions are factored into the forecast!")

# ── Forecast Results Display Function ─────────────────────────────────────────
def display_forecast_results(results, horizon, all_families, holiday_dates):
    st.markdown("---")
    st.subheader("🎯 Sales Forecast Results")
    st.markdown(f"*Next {horizon} days prediction*")

    if holiday_dates:
        holiday_impact = results[results['holiday_type'] == 'holiday'].groupby('date')['predicted_sales'].sum()
        if len(holiday_impact) > 0:
            avg_holiday_sales = holiday_impact.mean()
            avg_workday_sales = results[results['holiday_type'] == 'work day'].groupby('date')['predicted_sales'].sum().mean()
            if avg_workday_sales > 0:
                holiday_boost = ((avg_holiday_sales - avg_workday_sales) / avg_workday_sales) * 100
                st.success(f"🎉 **Holiday Effect Detected!** Sales on holidays are predicted to be **{holiday_boost:.1f}% higher** than regular days.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("💰 Total Forecast", f"{results['predicted_sales'].sum():,.0f}")
    with col2:
        st.metric("📈 Daily Average", f"{results['predicted_sales'].mean():,.2f}")
    with col3:
        st.metric("⚡ Peak Day", f"{results['predicted_sales'].max():,.0f}")
    with col4:
        st.metric("📅 Forecast Days", horizon)

    st.markdown("---")
    st.subheader("📊 Forecast by Category")
    family_summary = results.groupby('family').agg({
        'predicted_sales': ['sum', 'mean', 'std']
    }).round(2)
    family_summary.columns = ['Total Sales', 'Daily Average', 'Std Dev']
    family_summary['% of Total'] = (family_summary['Total Sales'] / family_summary['Total Sales'].sum() * 100).round(1)
    family_summary = family_summary.sort_values('Total Sales', ascending=False)
    st.dataframe(family_summary, use_container_width=True)

    st.markdown("---")
    st.subheader("🔍 Detailed Category Analysis")
    selected_families = st.multiselect(
        "Select categories to analyze:",
        options=all_families,
        default=all_families[:3] if len(all_families) > 3 else all_families,
        help="Choose one or more product families to view detailed forecasts"
    )

    if not selected_families:
        st.warning("Please select at least one category to view details.")
    else:
        filtered_results = results[results['family'].isin(selected_families)].copy()

        # Tab 1: Trends & Comparison
        tab1, tab2, tab3, tab4 = st.tabs([
            "📈 Trends & Comparison",
            "🏷️ Individual Category View",
            "📅 Holiday Impact",
            "📋 Detailed Data"
        ])

        with tab1:
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Line Chart - Sales Comparison")
                fig_line = px.line(
                    filtered_results,
                    x='date', y='predicted_sales', color='family',
                    title="Sales Forecast Comparison",
                    markers=True,
                    labels={'predicted_sales': 'Predicted Unit Sales', 'date': 'Date', 'family': 'Product Family'},
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                fig_line.update_traces(line=dict(width=2.5))
                fig_line.update_layout(legend_title_text='Category', hovermode='x unified')
                fig_line = add_holiday_lines(fig_line, holiday_dates)
                st.plotly_chart(fig_line, use_container_width=True)

            with col2:
                st.markdown("#### Area Chart - Sales Distribution")
                fig_area = px.area(
                    filtered_results,
                    x='date', y='predicted_sales', color='family',
                    title="Stacked Forecast by Category",
                    labels={'predicted_sales': 'Predicted Sales', 'date': 'Date', 'family': 'Product Family'}
                )
                fig_area = add_holiday_lines(fig_area, holiday_dates, show_label=False)
                st.plotly_chart(fig_area, use_container_width=True)

            st.markdown("#### Percentage Distribution (Normalized View)")
            daily_totals = filtered_results.groupby('date')['predicted_sales'].transform('sum')
            filtered_results['percentage'] = (filtered_results['predicted_sales'] / daily_totals) * 100

            fig_percentage = px.area(
                filtered_results,
                x='date', y='percentage', color='family',
                title="Daily Sales Distribution (%)",
                labels={'percentage': 'Percentage of Daily Sales (%)', 'date': 'Date', 'family': 'Product Family'}
            )
            fig_percentage.update_layout(yaxis_title='Percentage (%)', yaxis_range=[0, 100], legend_title_text='Category')
            fig_percentage = add_holiday_lines(fig_percentage, holiday_dates, show_label=False)
            st.plotly_chart(fig_percentage, use_container_width=True)

        with tab2:
            st.markdown("### Individual Category Analysis")
            individual_family = st.selectbox(
                "Select a category for detailed view:",
                options=selected_families,
                key="individual_family"
            )

            family_results = results[results['family'] == individual_family].copy()

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Sales", f"{family_results['predicted_sales'].sum():,.0f}")
            with col2:
                st.metric("Daily Average", f"{family_results['predicted_sales'].mean():,.2f}")
            with col3:
                max_sales = family_results['predicted_sales'].max()
                max_date = family_results.loc[family_results['predicted_sales'].idxmax(), 'date']
                st.metric("Peak Day", f"{max_sales:,.0f}")
                st.caption(f"on {max_date.strftime('%Y-%m-%d')}")
            with col4:
                st.metric("Contribution", f"{(family_results['predicted_sales'].sum() / results['predicted_sales'].sum() * 100):.1f}%")

            fig_individual = go.Figure()
            fig_individual.add_trace(go.Scatter(
                x=family_results['date'], y=family_results['predicted_sales'],
                fill='tozeroy', mode='lines+markers',
                line=dict(width=3, color='rgb(0, 100, 200)'),
                marker=dict(size=8, color='rgb(0, 100, 200)'),
                name=individual_family
            ))
            fig_individual = add_holiday_lines(fig_individual, holiday_dates, show_label=False)
            fig_individual.update_layout(
                title=f"Forecast for {individual_family} — Next {horizon} Days",
                xaxis_title="Date", yaxis_title="Predicted Unit Sales",
                hovermode='x unified'
            )
            st.plotly_chart(fig_individual, use_container_width=True)

            st.markdown("### Daily Breakdown")
            family_display = family_results[['date', 'holiday_type', 'predicted_sales']].copy()
            family_display['predicted_sales'] = family_display['predicted_sales'].round(2)
            family_display = family_display.set_index('date')
            st.dataframe(family_display, use_container_width=True)

        with tab3:
            st.markdown("### 📅 Holiday Impact Analysis")

            holiday_sales = results[results['holiday_type'] == 'holiday']
            workday_sales = results[results['holiday_type'] == 'work day']

            if len(holiday_sales) > 0 and len(workday_sales) > 0:
                col1, col2, col3 = st.columns(3)
                with col1:
                    avg_holiday = holiday_sales.groupby('date')['predicted_sales'].sum().mean()
                    avg_workday = workday_sales.groupby('date')['predicted_sales'].sum().mean()
                    st.metric("Avg Holiday Sales", f"{avg_holiday:,.0f}")
                    st.caption(f"vs {avg_workday:,.0f} on work days")
                with col2:
                    total_holiday = holiday_sales['predicted_sales'].sum()
                    total_workday = workday_sales['predicted_sales'].sum()
                    st.metric("Total Holiday Sales", f"{total_holiday:,.0f}")
                    st.caption(f"vs {total_workday:,.0f} on work days")
                with col3:
                    holiday_boost = ((avg_holiday - avg_workday) / avg_workday) * 100 if avg_workday > 0 else 0
                    st.metric("Holiday Boost", f"+{holiday_boost:.1f}%", delta=f"{holiday_boost:.1f}%" if holiday_boost > 0 else None)

                st.markdown("#### Daily Sales Comparison")
                daily_totals_df = results.groupby('date').agg(
                    predicted_sales=('predicted_sales', 'sum'),
                    holiday_type=('holiday_type', 'first')
                ).reset_index()

                fig_holiday_compare = px.bar(
                    daily_totals_df,
                    x='date', y='predicted_sales', color='holiday_type',
                    title="Daily Total Sales - Holiday vs Work Day",
                    labels={'predicted_sales': 'Total Sales', 'date': 'Date', 'holiday_type': 'Day Type'},
                    color_discrete_map={'holiday': 'red', 'work day': 'blue'}
                )
                st.plotly_chart(fig_holiday_compare, use_container_width=True)

                st.markdown("#### Family Performance on Holidays")
                holiday_family_performance = holiday_sales.groupby('family')['predicted_sales'].agg(['sum', 'mean']).round(2)
                holiday_family_performance.columns = ['Total Holiday Sales', 'Avg Daily on Holidays']
                workday_family = workday_sales.groupby('family')['predicted_sales'].mean().round(2)
                holiday_family_performance['Avg Workday Sales'] = workday_family
                holiday_family_performance['Holiday Lift %'] = (
                    (holiday_family_performance['Avg Daily on Holidays'] - holiday_family_performance['Avg Workday Sales']) /
                    holiday_family_performance['Avg Workday Sales'] * 100
                ).round(1)
                st.dataframe(holiday_family_performance, use_container_width=True)

            else:
                st.info("No holidays selected in the forecast period. Configure holidays above to see impact analysis.")

        with tab4:
            st.markdown("### 📋 Detailed Forecast Data")
            st.dataframe(
                filtered_results[['date', 'family', 'holiday_type', 'predicted_sales']]
                .sort_values(['date', 'family'])
                .reset_index(drop=True)
                .round(2),
                use_container_width=True, height=400
            )

            st.markdown("### 📊 Pivot Table View")
            pivot_display = filtered_results.pivot_table(
                index='date', columns='family', values='predicted_sales', aggfunc='sum'
            ).fillna(0).round(2)
            st.dataframe(pivot_display, use_container_width=True, height=400)

            st.markdown("### 📈 Summary Statistics by Family")
            summary_stats = filtered_results.groupby('family')['predicted_sales'].agg([
                ('Total Sales', 'sum'),
                ('Daily Average', 'mean'),
                ('Max Daily', 'max'),
                ('Min Daily', 'min'),
                ('Std Dev', 'std')
            ]).round(2)
            summary_stats['% of Total'] = (
                summary_stats['Total Sales'] / results['predicted_sales'].sum() * 100
            ).round(1)
            st.dataframe(summary_stats, use_container_width=True)

            st.markdown("### 💾 Export Data")
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="📥 Download Selected Categories",
                    data=filtered_results.to_csv(index=False),
                    file_name=f"smartstock_forecast_selected_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col2:
                st.download_button(
                    label="📥 Download All Categories",
                    data=results.to_csv(index=False),
                    file_name=f"smartstock_forecast_all_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

# ── Main App ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📦 SMARTSTOCK</h1>
    <p style="font-size: 1.2rem;">AI-Powered Grocery Sales Predictor</p>
    <p style="font-size: 0.9rem; opacity: 0.9;">Optimize your inventory with machine learning forecasts</p>
</div>
""", unsafe_allow_html=True)

st.markdown("Upload your historical sales data and let AI predict future demand.")
st.info("📋 **Required CSV columns:** `date` · `family` · `onpromotion` · `holiday_type` · `unit_sales`")

uploaded_file = st.file_uploader("Upload your historical CSV file", type=['csv'])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df['date'] = pd.to_datetime(df['date'])

    with st.expander("📄 Preview Uploaded Data", expanded=False):
        st.dataframe(df.head())
        st.caption(f"Data range: **{df['date'].min().date()}** to **{df['date'].max().date()}** | "
                   f"Categories: **{df['family'].nunique()}** | Rows: **{len(df):,}**")

    show_historical_dashboard(df)
    analyze_data_scale(df)

    st.markdown("---")
    st.subheader("⚙️ Forecast Configuration")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        horizon = st.radio(
            "Select forecast period:",
            options=[7, 14, 30],
            format_func=lambda x: f"📅 {x} days  (until {(df['date'].max() + timedelta(days=x)).date()})",
            horizontal=True
        )

    future_dates_list = [df['date'].max() + timedelta(days=i+1) for i in range(horizon)]

    with st.expander("🎯 Configure Holidays", expanded=True):
        st.markdown("Mark any special dates that might affect sales (holidays, events, etc.):")
        holiday_dates = holiday_selector(future_dates_list)

        if holiday_dates:
            st.success(f"✅ {len(holiday_dates)} date(s) marked as holidays")
        else:
            st.info("ℹ️ No holidays selected. Regular work days assumed.")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_clicked = st.button(
            f"🚀 Generate {horizon}-Day Forecast",
            type="primary",
            use_container_width=True
        )

    if predict_clicked:
        with st.spinner(f"🔄 Generating {horizon}-day forecast... This may take a moment."):
            model, _ = load_model_and_preprocessor()

            if model is None:
                st.error("❌ Failed to load model. Please check that 'model_final.joblib' exists.")
                st.stop()

            results = generate_forecast_iteratively(df, model, horizon, holiday_dates)

        if results is not None and len(results) > 0:
            st.balloons()
            st.success(f"✅ Forecast complete! Predicted sales from **{(df['date'].max() + timedelta(days=1)).date()}** to **{(df['date'].max() + timedelta(days=horizon)).date()}**")

            st.session_state['forecast_results'] = results
            st.session_state['horizon'] = horizon
            st.session_state['all_families'] = sorted(df['family'].unique())
            st.session_state['holiday_dates'] = holiday_dates
            
            display_forecast_results(results, horizon, sorted(df['family'].unique()), holiday_dates)

    elif 'forecast_results' in st.session_state:
        display_forecast_results(
            st.session_state['forecast_results'],
            st.session_state['horizon'],
            st.session_state['all_families'],
            st.session_state.get('holiday_dates', {})
        )
    
    st.markdown("---")
    if st.button("🔄 Start Over", use_container_width=True):
        for key in ['forecast_results', 'horizon', 'all_families', 'holiday_dates']:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

else:
    st.info("👈 **Get Started:** Upload your CSV file to begin forecasting")