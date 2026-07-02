# -*- coding: utf-8 -*-
"""
ETF综合状态评分系统（30天/MA5/MA10/MA20版本）
新增：当天评分 + 30日评分对比
五维度：趋势方向35% + 趋势强度20% + 动量15% + 风险15% + 资金15%
数据源：Tushare
"""

import matplotlib

matplotlib.use('TkAgg')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，避免 Tk 线程冲突；必须在主模块 import 前设置（先到先得）
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# ==================== 修复中文显示 ====================
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Heiti SC']
plt.rcParams['axes.unicode_minus'] = False
print("✓ 中文字体已配置")

# ==================== Tushare配置 ====================
import tinyshare as ts

# ========== 👇 请在这里填入你的 Tushare Token ==========
ts.set_token('ec2kfc8EjTVFfBCt2enh6GPQBOXf7gmHE9vUi28bv3rdk020CiwdF0tI015c7d4f')
# =====================================================

pro = ts.pro_api()

# ==================== 配置ETF列表 ====================
ETF_LIST = [
    {'code': '510300.SH', 'name': '沪深300ETF', 'type': '宽基'},
    {'code': '510500.SH', 'name': '中证500ETF', 'type': '宽基'},
    {'code': '159915.SZ', 'name': '创业板ETF', 'type': '宽基'},
    {'code': '588000.SH', 'name': '科创50ETF', 'type': '宽基'},
    {'code': '510880.SH', 'name': '红利ETF', 'type': '宽基'},

    # ===== 行业ETF =====
    {'code': '159883.SZ', 'name': '医疗器械ETF', 'type': '行业'},
    {'code': '159992.SZ', 'name': '创新药ETF', 'type': '行业'},
    {'code': '159530.SZ', 'name': '机器人', 'type': '行业'},
    {'code': '513120.SH', 'name': '港股创新药', 'type': '行业'},
    {'code': '515880.SH', 'name': '通信etf', 'type': '行业'},
    {'code': '159326.SZ', 'name': '电网设备etf', 'type': '行业'},
    {'code': '159735.SZ', 'name': '港股消费etf', 'type': '行业'},
    {'code': '512880.SH', 'name': '证券', 'type': '行业'},
    {'code': '588200.SH', 'name': '科创芯片', 'type': '行业'},
    {'code': '159516.SZ', 'name': '半导体设备', 'type': '行业'},
    {'code': '159995.SZ', 'name': '芯片', 'type': '行业'},
    {'code': '159870.SZ', 'name': '化工', 'type': '行业'},
    # ===== 商品/有色ETF =====
    {'code': '518880.SH', 'name': '黄金ETF', 'type': '商品'},
    {'code': '512400.SH', 'name': '有色金属ETF', 'type': '商品'},
]

# ==================== 日期配置 ====================
# ========== 👇 在这里输入你要查询的日期 ==========
TARGET_DATE = '20250701'  # 格式：YYYYMMDD，例如 20240101 表示2024年1月1日
# ================================================

# 如果你想查最新数据，把下面这行取消注释，并注释掉上面那行
# TARGET_DATE = datetime.now().strftime('%Y%m%d')
LOOKBACK_DAYS = 30
END_DATE = TARGET_DATE
START_DATE = (datetime.strptime(TARGET_DATE, '%Y%m%d') - timedelta(days=LOOKBACK_DAYS * 3)).strftime('%Y%m%d')

# ==================== 默认权重配置 ====================
DEFAULT_WEIGHTS = {
    'trend_direction': 0.35,
    'trend_strength': 0.20,
    'momentum': 0.15,
    'risk': 0.15,
    'fund_flow': 0.15,
}

print(f"共 {len(ETF_LIST)} 只ETF")
print(f"评估日期：{END_DATE}")
print(f"形态回看：过去 {LOOKBACK_DAYS} 个交易日")
print("=" * 80)


# ==================== 技术指标计算 ====================
def calc_adx(df, period=14):
    df['high_diff'] = df['high'].diff()
    df['low_diff'] = df['low'].diff()
    df['plus_dm'] = np.where((df['high_diff'] > df['low_diff']) & (df['high_diff'] > 0), df['high_diff'], 0)
    df['minus_dm'] = np.where((df['low_diff'] > df['high_diff']) & (df['low_diff'] > 0), df['low_diff'], 0)
    df['tr'] = np.maximum(
        df['high'] - df['low'],
        np.maximum(abs(df['high'] - df['close'].shift(1)), abs(df['low'] - df['close'].shift(1)))
    )
    df['atr_raw'] = df['tr'].rolling(period).mean()
    df['plus_di'] = 100 * (df['plus_dm'].rolling(period).mean() / df['atr_raw'])
    df['minus_di'] = 100 * (df['minus_dm'].rolling(period).mean() / df['atr_raw'])
    df['dx'] = 100 * abs(df['plus_di'] - df['minus_di']) / (df['plus_di'] + df['minus_di'])
    df['adx'] = df['dx'].rolling(period).mean()
    return df


def calc_indicators(df):
    """计算所有技术指标"""
    df['ma5'] = df['close'].rolling(5).mean()
    df['ma10'] = df['close'].rolling(10).mean()
    df['ma20'] = df['close'].rolling(20).mean()
    df['ma20_slope'] = df['ma20'] / df['ma20'].shift(5) - 1

    df['ema12'] = df['close'].ewm(span=12, adjust=False).mean()
    df['ema26'] = df['close'].ewm(span=26, adjust=False).mean()
    df['dif'] = df['ema12'] - df['ema26']
    df['dea'] = df['dif'].ewm(span=9, adjust=False).mean()
    df['macd'] = df['dif'] - df['dea']

    df['roc'] = df['close'] / df['close'].shift(10) - 1
    df['momentum'] = df['close'] - df['close'].shift(10)

    df = calc_adx(df)
    df['atr'] = df['tr'].rolling(14).mean()
    df['volatility'] = df['close'].rolling(20).std() / df['close'].rolling(20).mean()
    df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()

    def calc_r2(series):
        if len(series) < 20:
            return np.nan
        y = np.array(series)
        x = np.arange(len(y))
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept
        ss_total = np.sum((y - np.mean(y)) ** 2)
        ss_residual = np.sum((y - y_pred) ** 2)
        return 1 - (ss_residual / ss_total) if ss_total > 0 else 0

    df['r2'] = df['close'].rolling(30).apply(calc_r2, raw=True)
    df['high_20'] = df['close'] == df['close'].rolling(20).max()
    df['high_60'] = df['close'] == df['close'].rolling(60).max()

    return df


def get_etf_data(code, start_date, end_date):
    try:
        df = ts.pro_bar(ts_code=code, asset='FD', start_date=start_date, end_date=end_date, adj='qfq')
        if df is None or df.empty:
            df = pro.fund_daily(ts_code=code, start_date=start_date, end_date=end_date)
        if df is None or df.empty:
            return None
        df.rename(columns={'trade_date': 'date', 'close': 'close', 'high': 'high',
                           'low': 'low', 'open': 'open', 'vol': 'volume'}, inplace=True)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        return df[['date', 'open', 'high', 'low', 'close', 'volume']]
    except Exception as e:
        return None


def get_benchmark_data():
    try:
        df = ts.pro_bar(ts_code='510300.SH', asset='FD', start_date=START_DATE, end_date=END_DATE, adj='qfq')
        if df is None or df.empty:
            return None
        df.rename(columns={'trade_date': 'date', 'close': 'close'}, inplace=True)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        return df
    except Exception:
        return None


# ==================== 单日评分函数（当天） ====================
def score_single_day(df, benchmark_df=None, weights=None):
    """只评估最新一天的五维度评分。weights: dict with keys trend_direction/trend_strength/momentum/risk/fund_flow"""
    w = weights if weights is not None else DEFAULT_WEIGHTS
    if df is None or len(df) < 30:
        return None

    latest = df.iloc[-1]
    period_df = df.tail(30).reset_index(drop=True)
    first = period_df.iloc[0]

    # 1. 趋势方向
    if latest['ma5'] > latest['ma10'] > latest['ma20']:
        ma_score = 100
    elif latest['ma5'] > latest['ma20']:
        ma_score = 75
    elif latest['ma10'] > latest['ma20']:
        ma_score = 50
    elif latest['ma5'] < latest['ma10'] < latest['ma20']:
        ma_score = 20
    else:
        ma_score = 40

    slope = latest['ma20_slope']
    if slope > 0.005:
        slope_score = 100
    elif slope > 0.002:
        slope_score = 80
    elif slope > 0:
        slope_score = 60
    elif slope > -0.002:
        slope_score = 35
    else:
        slope_score = 10

    if latest['close'] > latest['ma20']:
        deviation = (latest['close'] - latest['ma20']) / latest['ma20']
        if deviation > 0.05:
            price_pos_score = 100
        elif deviation > 0.02:
            price_pos_score = 80
        else:
            price_pos_score = 60
    else:
        deviation = (latest['ma20'] - latest['close']) / latest['ma20']
        if deviation > 0.05:
            price_pos_score = 10
        elif deviation > 0.02:
            price_pos_score = 25
        else:
            price_pos_score = 40

    if latest['high_20'] or latest['high_60']:
        high_score = 100
    else:
        high_20_max = df['close'].rolling(20).max().iloc[-1]
        if high_20_max > 0:
            distance = (latest['close'] - high_20_max) / high_20_max
            if distance > -0.02:
                high_score = 70
            elif distance > -0.05:
                high_score = 50
            else:
                high_score = 30
        else:
            high_score = 50

    if benchmark_df is not None and len(benchmark_df) >= 30:
        bench_latest = benchmark_df.iloc[-1]
        bench_first = benchmark_df.iloc[-30]
        bench_return = (bench_latest['close'] - bench_first['close']) / bench_first['close']
        etf_return = (latest['close'] - first['close']) / first['close']
        excess_return = etf_return - bench_return
        if excess_return > 0.03:
            excess_score = 100
        elif excess_return > 0.01:
            excess_score = 75
        elif excess_return > -0.01:
            excess_score = 50
        elif excess_return > -0.03:
            excess_score = 25
        else:
            excess_score = 10
    else:
        excess_score = 50

    trend_direction = ma_score * 0.40 + slope_score * 0.25 + price_pos_score * 0.20 + high_score * 0.15 + excess_score * 0.10

    # 2. 趋势强度
    adx = latest['adx']
    if not pd.isna(adx):
        if adx > 50:
            adx_score = 100
        elif adx > 35:
            adx_score = 85
        elif adx > 25:
            adx_score = 70
        elif adx > 20:
            adx_score = 50
        elif adx > 15:
            adx_score = 30
        else:
            adx_score = 10
    else:
        adx_score = 30

    r2 = latest['r2']
    if not pd.isna(r2):
        if r2 > 0.6:
            r2_score = 100
        elif r2 > 0.3:
            r2_score = 70
        elif r2 > 0.15:
            r2_score = 50
        else:
            r2_score = 25
    else:
        r2_score = 50

    rs = (latest['close'] / first['close']) - 1
    rs_score = min(100, 50 + rs * 200) if not pd.isna(rs) else 50

    trend_strength = adx_score * 0.40 + r2_score * 0.30 + rs_score * 0.30

    # 3. 动量
    if not pd.isna(latest['dif']) and not pd.isna(latest['dea']):
        if latest['dif'] > latest['dea'] and latest['dif'] > 0:
            macd_score = 100
        elif latest['dif'] > latest['dea']:
            macd_score = 70
        elif latest['dif'] > 0:
            macd_score = 50
        else:
            macd_score = 20
        if len(period_df) >= 5:
            macd_hist = period_df['macd'].dropna()
            if len(macd_hist) >= 5 and macd_hist.iloc[-1] > macd_hist.iloc[-5]:
                macd_score = min(100, macd_score + 10)
    else:
        macd_score = 40

    roc = latest['roc']
    if not pd.isna(roc):
        if roc > 0.05:
            roc_score = 100
        elif roc > 0.02:
            roc_score = 75
        elif roc > 0:
            roc_score = 55
        elif roc > -0.02:
            roc_score = 35
        elif roc > -0.05:
            roc_score = 20
        else:
            roc_score = 10
    else:
        roc_score = 50

    mom = latest['momentum']
    if not pd.isna(mom):
        if mom > 0:
            mom_score = min(100, 50 + mom / latest['close'] * 200)
        else:
            mom_score = max(10, 50 + mom / latest['close'] * 200)
    else:
        mom_score = 50

    momentum = macd_score * 0.40 + roc_score * 0.30 + mom_score * 0.30

    # 4. 风险
    atr = latest['atr']
    avg_price = latest['close']
    if not pd.isna(atr) and avg_price > 0:
        atr_pct = atr / avg_price
        if atr_pct < 0.01:
            atr_score = 90
        elif atr_pct < 0.02:
            atr_score = 75
        elif atr_pct < 0.03:
            atr_score = 60
        elif atr_pct < 0.04:
            atr_score = 40
        else:
            atr_score = 20
    else:
        atr_score = 50

    cummax = period_df['close'].expanding().max()
    drawdown = (cummax - period_df['close']) / cummax
    max_drawdown = drawdown.max()
    if max_drawdown < 0.03:
        dd_score = 100
    elif max_drawdown < 0.05:
        dd_score = 85
    elif max_drawdown < 0.08:
        dd_score = 70
    elif max_drawdown < 0.12:
        dd_score = 50
    elif max_drawdown < 0.18:
        dd_score = 30
    else:
        dd_score = 10

    vol = latest['volatility']
    if not pd.isna(vol):
        if vol < 0.01:
            vol_score = 90
        elif vol < 0.02:
            vol_score = 70
        elif vol < 0.03:
            vol_score = 50
        elif vol < 0.04:
            vol_score = 30
        else:
            vol_score = 15
    else:
        vol_score = 50

    risk = atr_score * 0.40 + dd_score * 0.35 + vol_score * 0.25

    # 5. 资金
    if 'volume' in df.columns and 'volume' in period_df.columns:
        current_vol = latest['volume']
        avg_vol = period_df['volume'].mean()
        if avg_vol > 0:
            vol_ratio = current_vol / avg_vol
            if vol_ratio > 1.5:
                vol_ratio_score = 100
            elif vol_ratio > 1.2:
                vol_ratio_score = 80
            elif vol_ratio > 0.8:
                vol_ratio_score = 60
            elif vol_ratio > 0.5:
                vol_ratio_score = 35
            else:
                vol_ratio_score = 20
        else:
            vol_ratio_score = 50
    else:
        vol_ratio_score = 50

    if 'obv' in df.columns and len(df) >= 10:
        obv_current = latest['obv']
        obv_10_ago = df['obv'].iloc[-10] if len(df) >= 10 else obv_current
        obv_trend = (obv_current - obv_10_ago) / abs(obv_10_ago) if abs(obv_10_ago) > 0 else 0
        if obv_trend > 0.05:
            obv_score = 100
        elif obv_trend > 0.02:
            obv_score = 75
        elif obv_trend > -0.02:
            obv_score = 55
        elif obv_trend > -0.05:
            obv_score = 30
        else:
            obv_score = 10
    else:
        obv_score = 50

    if 'volume' in df.columns:
        turnover = latest['close'] * latest['volume']
        avg_turnover = (period_df['close'] * period_df['volume']).mean()
        if avg_turnover > 0:
            turnover_ratio = turnover / avg_turnover
            if turnover_ratio > 1.5:
                turnover_score = 100
            elif turnover_ratio > 1.2:
                turnover_score = 80
            elif turnover_ratio > 0.8:
                turnover_score = 60
            elif turnover_ratio > 0.5:
                turnover_score = 35
            else:
                turnover_score = 20
        else:
            turnover_score = 50
    else:
        turnover_score = 50

    fund_flow = vol_ratio_score * 0.40 + obv_score * 0.30 + turnover_score * 0.30

    total_score = (trend_direction * w['trend_direction'] + trend_strength * w['trend_strength'] +
                   momentum * w['momentum'] + risk * w['risk'] + fund_flow * w['fund_flow'])

    return {
        'total_score': round(total_score, 1),
        'trend_direction': round(trend_direction, 1),
        'trend_strength': round(trend_strength, 1),
        'momentum': round(momentum, 1),
        'risk': round(risk, 1),
        'fund_flow': round(fund_flow, 1),
        'price': latest['close'],
        'ma5': latest['ma5'],
        'ma20': latest['ma20'],
        'ma10': latest['ma10'],
        'adx': adx,
        'dif': latest['dif'],
        'dea': latest['dea'],
        'date': df['date'].iloc[-1]
    }


def score_single_day_history(df, benchmark_df=None, weights=None):
    """逐日计算过去每天的当日评分，返回DataFrame用于5日均值计算"""
    if df is None or len(df) < 35:
        return None

    scores = []
    for i in range(30, len(df)):
        sub_df = df.iloc[:i + 1].copy()
        score = score_single_day(sub_df, benchmark_df, weights)
        if score is not None:
            scores.append({
                'date': df.iloc[i]['date'],
                'total_score': score['total_score']
            })

    if len(scores) < 5:
        return None

    return pd.DataFrame(scores)


# ==================== 30日评分函数 ====================
def score_30day(df, benchmark_df=None, weights=None):
    """评估过去30天的五维度评分（取30天均值）。weights: dict with keys trend_direction/trend_strength/momentum/risk/fund_flow"""
    w = weights if weights is not None else DEFAULT_WEIGHTS
    if df is None or len(df) < 30:
        return None

    period_df = df.tail(30).reset_index(drop=True)
    latest = period_df.iloc[-1]
    first = period_df.iloc[0]

    # 计算30日平均的均线排列得分
    ma5_mean = period_df['ma5'].mean()
    ma10_mean = period_df['ma10'].mean()
    ma20_mean = period_df['ma20'].mean()

    if ma5_mean > ma10_mean > ma20_mean:
        ma_score = 100
    elif ma5_mean > ma20_mean:
        ma_score = 75
    elif ma10_mean > ma20_mean:
        ma_score = 50
    else:
        ma_score = 20

    slope_mean = period_df['ma20_slope'].mean()
    if slope_mean > 0.005:
        slope_score = 100
    elif slope_mean > 0.002:
        slope_score = 80
    elif slope_mean > 0:
        slope_score = 60
    elif slope_mean > -0.002:
        slope_score = 35
    else:
        slope_score = 10

    close_mean = period_df['close'].mean()
    ma20_mean_val = period_df['ma20'].mean()
    if close_mean > ma20_mean_val:
        deviation = (close_mean - ma20_mean_val) / ma20_mean_val
        if deviation > 0.05:
            price_pos_score = 100
        elif deviation > 0.02:
            price_pos_score = 80
        else:
            price_pos_score = 60
    else:
        deviation = (ma20_mean_val - close_mean) / ma20_mean_val
        if deviation > 0.05:
            price_pos_score = 10
        elif deviation > 0.02:
            price_pos_score = 25
        else:
            price_pos_score = 40

    high_ratio = period_df['high_20'].sum() / len(period_df)
    high_score = min(100, high_ratio * 100)

    if benchmark_df is not None and len(benchmark_df) >= 30:
        bench_period = benchmark_df.tail(30)
        bench_first = bench_period.iloc[0]
        bench_last = bench_period.iloc[-1]
        bench_return = (bench_last['close'] - bench_first['close']) / bench_first['close']
        etf_return = (latest['close'] - first['close']) / first['close']
        excess_return = etf_return - bench_return
        if excess_return > 0.03:
            excess_score = 100
        elif excess_return > 0.01:
            excess_score = 75
        elif excess_return > -0.01:
            excess_score = 50
        elif excess_return > -0.03:
            excess_score = 25
        else:
            excess_score = 10
    else:
        excess_score = 50

    trend_direction = ma_score * 0.40 + slope_score * 0.25 + price_pos_score * 0.20 + high_score * 0.15 + excess_score * 0.10

    adx_mean = period_df['adx'].mean()
    if not pd.isna(adx_mean):
        if adx_mean > 50:
            adx_score = 100
        elif adx_mean > 35:
            adx_score = 85
        elif adx_mean > 25:
            adx_score = 70
        elif adx_mean > 20:
            adx_score = 50
        elif adx_mean > 15:
            adx_score = 30
        else:
            adx_score = 10
    else:
        adx_score = 30

    r2_mean = period_df['r2'].mean()
    if not pd.isna(r2_mean):
        if r2_mean > 0.6:
            r2_score = 100
        elif r2_mean > 0.3:
            r2_score = 70
        elif r2_mean > 0.15:
            r2_score = 50
        else:
            r2_score = 25
    else:
        r2_score = 50

    rs = (latest['close'] / first['close']) - 1
    rs_score = min(100, 50 + rs * 200) if not pd.isna(rs) else 50

    trend_strength = adx_score * 0.40 + r2_score * 0.30 + rs_score * 0.30

    dif_mean = period_df['dif'].mean()
    dea_mean = period_df['dea'].mean()
    if not pd.isna(dif_mean) and not pd.isna(dea_mean):
        if dif_mean > dea_mean and dif_mean > 0:
            macd_score = 100
        elif dif_mean > dea_mean:
            macd_score = 70
        elif dif_mean > 0:
            macd_score = 50
        else:
            macd_score = 20
    else:
        macd_score = 40

    roc_mean = period_df['roc'].mean()
    if not pd.isna(roc_mean):
        if roc_mean > 0.05:
            roc_score = 100
        elif roc_mean > 0.02:
            roc_score = 75
        elif roc_mean > 0:
            roc_score = 55
        elif roc_mean > -0.02:
            roc_score = 35
        elif roc_mean > -0.05:
            roc_score = 20
        else:
            roc_score = 10
    else:
        roc_score = 50

    mom_mean = period_df['momentum'].mean()
    if not pd.isna(mom_mean):
        if mom_mean > 0:
            mom_score = min(100, 50 + mom_mean / latest['close'] * 200)
        else:
            mom_score = max(10, 50 + mom_mean / latest['close'] * 200)
    else:
        mom_score = 50

    momentum = macd_score * 0.40 + roc_score * 0.30 + mom_score * 0.30

    atr_mean = period_df['atr'].mean()
    avg_price = period_df['close'].mean()
    if not pd.isna(atr_mean) and avg_price > 0:
        atr_pct = atr_mean / avg_price
        if atr_pct < 0.01:
            atr_score = 90
        elif atr_pct < 0.02:
            atr_score = 75
        elif atr_pct < 0.03:
            atr_score = 60
        elif atr_pct < 0.04:
            atr_score = 40
        else:
            atr_score = 20
    else:
        atr_score = 50

    cummax = period_df['close'].expanding().max()
    drawdown = (cummax - period_df['close']) / cummax
    max_drawdown = drawdown.max()
    if max_drawdown < 0.03:
        dd_score = 100
    elif max_drawdown < 0.05:
        dd_score = 85
    elif max_drawdown < 0.08:
        dd_score = 70
    elif max_drawdown < 0.12:
        dd_score = 50
    elif max_drawdown < 0.18:
        dd_score = 30
    else:
        dd_score = 10

    vol_mean = period_df['volatility'].mean()
    if not pd.isna(vol_mean):
        if vol_mean < 0.01:
            vol_score = 90
        elif vol_mean < 0.02:
            vol_score = 70
        elif vol_mean < 0.03:
            vol_score = 50
        elif vol_mean < 0.04:
            vol_score = 30
        else:
            vol_score = 15
    else:
        vol_score = 50

    risk = atr_score * 0.40 + dd_score * 0.35 + vol_score * 0.25

    vol_ratio_score = 50
    obv_mean = period_df['obv'].mean()
    obv_first = period_df['obv'].iloc[0] if len(period_df) > 0 else obv_mean
    obv_trend = (obv_mean - obv_first) / abs(obv_first) if abs(obv_first) > 0 else 0
    if obv_trend > 0.05:
        obv_score = 100
    elif obv_trend > 0.02:
        obv_score = 75
    elif obv_trend > -0.02:
        obv_score = 55
    elif obv_trend > -0.05:
        obv_score = 30
    else:
        obv_score = 10

    turnover_mean = (period_df['close'] * period_df['volume']).mean()
    turnover_first = (period_df['close'].iloc[0] * period_df['volume'].iloc[0]) if len(period_df) > 0 else turnover_mean
    turnover_ratio = turnover_mean / turnover_first if turnover_first > 0 else 1
    if turnover_ratio > 1.5:
        turnover_score = 100
    elif turnover_ratio > 1.2:
        turnover_score = 80
    elif turnover_ratio > 0.8:
        turnover_score = 60
    elif turnover_ratio > 0.5:
        turnover_score = 35
    else:
        turnover_score = 20

    fund_flow = vol_ratio_score * 0.40 + obv_score * 0.30 + turnover_score * 0.30

    total_score = (trend_direction * w['trend_direction'] + trend_strength * w['trend_strength'] +
                   momentum * w['momentum'] + risk * w['risk'] + fund_flow * w['fund_flow'])

    return {
        'total_score': round(total_score, 1),
        'trend_direction': round(trend_direction, 1),
        'trend_strength': round(trend_strength, 1),
        'momentum': round(momentum, 1),
        'risk': round(risk, 1),
        'fund_flow': round(fund_flow, 1),
        'date': df['date'].iloc[-1]
    }


# ==================== 主程序 ====================
if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("【ETF综合状态评分系统 - 当天 vs 30日对比】")
    print("=" * 80)
    print(f"评估日期：{datetime.now().strftime('%Y-%m-%d')}")
    print(f"回看天数：{LOOKBACK_DAYS}天")
    print(f"均线系统：MA5 / MA10 / MA20")
    print(f"评分维度：趋势方向35% + 趋势强度20% + 动量15% + 风险15% + 资金15%")
    print("=" * 80)
    
    benchmark_df = get_benchmark_data()
    if benchmark_df is not None:
        print("✓ 已获取沪深300基准数据")
    
    results = []
    
    for etf in ETF_LIST:
        code = etf['code']
        name = etf['name']
        etf_type = etf['type']
    
        print(f"\n📊 评估 {name} ({code}) ...")
    
        df = get_etf_data(code, START_DATE, END_DATE)
        if df is None or len(df) < LOOKBACK_DAYS:
            print(f"  ❌ 数据不足，跳过")
            continue
    
        df = calc_indicators(df)
    
        day_score = score_single_day(df, benchmark_df)
        month_score = score_30day(df, benchmark_df)
    
        if day_score is None or month_score is None:
            print(f"  ❌ 评分失败，跳过")
            continue
    
        gap = day_score['total_score'] - month_score['total_score']
    
        # 计算5日均值
        history_scores = score_single_day_history(df, benchmark_df)
        if history_scores is not None and len(history_scores) >= 5:
            day_5_avg = round(history_scores.tail(5)['total_score'].mean(), 1)
            gap_5 = round(day_score['total_score'] - day_5_avg, 1)
        else:
            day_5_avg = None
            gap_5 = None
    
        # 判断状态
        if day_score['total_score'] >= 60 and month_score['total_score'] >= 60:
            status = "🟢 强势延续"
            suggestion = "趋势向上且当前强势，积极做多"
        elif day_score['total_score'] >= 60 and month_score['total_score'] >= 45:
            status = "🟡 短期强势"
            suggestion = "短期走强但趋势未明，轻仓试探"
        elif day_score['total_score'] >= 60 and month_score['total_score'] < 45:
            status = "🟠 反弹行情"
            suggestion = "短期反弹但趋势向下，逢高减仓"
        elif day_score['total_score'] < 60 and month_score['total_score'] >= 60:
            status = "🟡 健康回调"
            suggestion = "趋势向上中的回调，关注买入机会"
        elif day_score['total_score'] < 60 and month_score['total_score'] >= 45:
            status = "🟠 方向不明"
            suggestion = "震荡市中方向不明，观望为主"
        else:
            status = "🔴 弱势延续"
            suggestion = "趋势向下且当前弱势，空仓回避"
    
        result = {
            'name': name,
            'code': code,
            'type': etf_type,
            'day_total': day_score['total_score'],
            'day_trend': day_score['trend_direction'],
            'day_strength': day_score['trend_strength'],
            'day_momentum': day_score['momentum'],
            'day_risk': day_score['risk'],
            'day_fund': day_score['fund_flow'],
            'month_total': month_score['total_score'],
            'month_trend': month_score['trend_direction'],
            'month_strength': month_score['trend_strength'],
            'month_momentum': month_score['momentum'],
            'month_risk': month_score['risk'],
            'month_fund': month_score['fund_flow'],
            'gap': round(gap, 1),
            'status': status,
            'suggestion': suggestion,
            'date': day_score['date'],
            'price': day_score['price'],
            'ma5': day_score['ma5'],
            'ma20': day_score['ma20'],
            'ma10': day_score['ma10'],
            'adx': day_score['adx'],
            'dif': day_score['dif'],
            'dea': day_score['dea'],
            'day_5_avg': day_5_avg,
            'gap_5': gap_5,
        }
        results.append(result)
    
    # ==================== 按类型分组输出 ====================
    print("\n" + "=" * 80)
    print("【按类型分组综合评分报告】")
    print("=" * 80)
    
    type_groups = {}
    for r in results:
        t = r['type']
        if t not in type_groups:
            type_groups[t] = []
        type_groups[t].append(r)
    
    for etf_type, group in type_groups.items():
        sorted_group = sorted(group, key=lambda x: x['day_total'], reverse=True)
        print(f"\n📁 {etf_type}ETF ({len(sorted_group)}只):")
        print("-" * 140)
        print(
            f"{'排名':<4} {'ETF名称':<14} {'代码':<12} {'当日总分':<8} {'30日总分':<8} {'差距':<8} {'当日趋势':<8} {'当日强度':<8} {'当日动量':<8} {'当日风险':<8} {'当日资金':<8}")
        print("-" * 140)
        for i, r in enumerate(sorted_group, 1):
            gap_str = f"+{r['gap']}" if r['gap'] > 0 else str(r['gap'])
            print(
                f"{i:<4} {r['name']:<14} {r['code']:<12} {r['day_total']:>6.1f}  {r['month_total']:>6.1f}  {gap_str:>6}  {r['day_trend']:>8.1f}  {r['day_strength']:>8.1f}  {r['day_momentum']:>8.1f}  {r['day_risk']:>8.1f}  {r['day_fund']:>8.1f}")
        print("-" * 140)
    
        # ==================== 详细诊断输出（按你要求的格式） ====================
        print(f"\n📋 {etf_type}ETF 形态诊断:")
        print("-" * 100)
        for r in sorted_group:
            status_icon = "🟢" if r['day_total'] >= 60 else "🟡" if r['day_total'] >= 45 else "🔴"
    
            # 判断均线排列状态
            if r['ma5'] > r['ma20'] > r['ma10']:
                ma_status = "✅"
            else:
                ma_status = "❌"
    
            # 判断ADX状态
            if not pd.isna(r['adx']):
                if r['adx'] > 25:
                    adx_status = "强势"
                elif r['adx'] < 20:
                    adx_status = "弱势"
                else:
                    adx_status = "中性"
            else:
                adx_status = "N/A"
    
            # 判断MACD状态
            if not pd.isna(r['dif']) and not pd.isna(r['dea']):
                macd_status = "金叉" if r['dif'] > r['dea'] else "死叉"
            else:
                macd_status = "N/A"
    
            # 计算价格偏离度
            if r['price'] > r['ma20']:
                deviation = (r['price'] - r['ma20']) / r['ma20'] * 100
                price_line = f"价格({r['price']:.3f}) > MA20({r['ma20']:.3f}) 偏离+{deviation:.1f}%"
            else:
                deviation = (r['ma20'] - r['price']) / r['ma20'] * 100
                price_line = f"价格({r['price']:.3f}) < MA20({r['ma20']:.3f}) 偏离-{deviation:.1f}%"
    
            # ---- 输出诊断 ----
            print(f"\n{status_icon} {r['name']} ({r['code']})")
            avg5_info = f" | 5日均值:{r['day_5_avg']:.1f}分" if r['day_5_avg'] is not None else ""
            print(f"   ├─ 综合评分: {r['day_total']:.1f}分 | 当天:{r['day_total']:.1f}分{avg5_info} | 形态:{r['month_total']:.1f}分")
            print(f"   ├─ 状态: {r['status']}")
            print(f"   ├─ 建议: {r['suggestion']}")
            print(f"   ├─ 最新价格: {r['price']:.3f} @ {r['date'].strftime('%Y-%m-%d')}")
            print(f"   ├─ 均线排列: MA5({r['ma5']:.3f}) > MA20({r['ma20']:.3f}) > MA10({r['ma10']:.3f}) {ma_status}")
            print(f"   ├─ ADX强度: ADX={r['adx']:.1f} ({adx_status})")
            print(f"   ├─ MACD强势: DIF({r['dif']:.4f}) > DEA({r['dea']:.4f}) ({macd_status})")
            print(f"   ├─ 价格位置: {price_line}")
            print(f"   ├─ 当日-30日差距: {r['gap']:+.1f}分")
            if r['day_5_avg'] is not None:
                gap5_color = "🟢" if r['gap_5'] >= 4 else "🔴" if r['gap_5'] <= -4 else "⚪"
                print(f"   └─ 5日均值: {r['day_5_avg']:.1f}分 | 当日-5日均值差距: {r['gap_5']:+.1f}分 {gap5_color}")
            else:
                print(f"   └─ 5日均值: 数据不足")
        print("-" * 100)
    
    # ==================== 全量综合排名 ====================
    print("\n" + "=" * 80)
    print("【全量综合排名（按当日总分排序）】")
    print("=" * 80)
    
    sorted_results = sorted(results, key=lambda x: x['day_total'], reverse=True)
    
    print("\n📋 综合排名（全部ETF）:")
    print("-" * 165)
    print(
        f"{'排名':<4} {'类型':<6} {'ETF名称':<14} {'代码':<12} {'当日总分':<8} {'5日均值':<8} {'30日总分':<8} {'差距':<8} {'当日趋势':<8} {'当日强度':<8} {'当日动量':<8} {'当日风险':<8} {'当日资金':<8} {'数据日期'}")
    print("-" * 165)
    
    for i, r in enumerate(sorted_results, 1):
        gap_str = f"+{r['gap']}" if r['gap'] > 0 else str(r['gap'])
        date_str = r['date'].strftime('%Y-%m-%d')
        avg5_str = f"{r['day_5_avg']:.1f}" if r['day_5_avg'] is not None else "N/A"
        print(
            f"{i:<4} {r['type']:<6} {r['name']:<14} {r['code']:<12} {r['day_total']:>6.1f}  {avg5_str:>6}  {r['month_total']:>6.1f}  {gap_str:>6}  {r['day_trend']:>8.1f}  {r['day_strength']:>8.1f}  {r['day_momentum']:>8.1f}  {r['day_risk']:>8.1f}  {r['day_fund']:>8.1f}  {date_str}")
    
    print("-" * 165)
    
    # ==================== 拐点检测 ====================
    print("\n" + "=" * 80)
    print("【拐点信号检测（当日 vs 30日差距分析）】")
    print("=" * 80)
    print("判断标准：差距 ≥ +8为向上拐点，≤ -8为向下拐点")
    print("-" * 80)
    
    for r in sorted_results:
        gap = r['gap']
        if gap >= 8:
            signal = "🟢 向上拐点"
            detail = f"当日({r['day_total']:.1f}) > 30日({r['month_total']:.1f})，差距{gap:+.1f}分，近期走强"
        elif gap >= 4:
            signal = "🟡 潜在向上拐点"
            detail = f"差距{gap:+.1f}分，需观察确认"
        elif gap <= -8:
            signal = "🔴 向下拐点"
            detail = f"当日({r['day_total']:.1f}) < 30日({r['month_total']:.1f})，差距{gap:+.1f}分，近期走弱"
        elif gap <= -4:
            signal = "🟠 潜在向下拐点"
            detail = f"差距{gap:+.1f}分，需观察确认"
        else:
            signal = "⚪ 无明显拐点"
            detail = f"差距{gap:+.1f}分，趋势延续"
    
        print(f"  {signal:14} | {r['name']:12} ({r['code']}) | {detail}")
    
    # ==================== 短期拐点检测 ====================
    print("\n" + "=" * 80)
    print("【短期拐点信号检测（当日 vs 5日均值差距分析）】")
    print("=" * 80)
    print("判断标准：差距 ≥ +5为短期向上，≤ -5为短期向下")
    print("-" * 80)
    
    for r in sorted_results:
        gap5 = r.get('gap_5')
        if gap5 is None:
            signal = "⚪ 数据不足"
            detail = "5日均值数据不足，无法判断"
        elif gap5 >= 5:
            signal = "🟢 短期向上"
            detail = f"当日({r['day_total']:.1f}) > 5日均值({r['day_5_avg']:.1f})，差距{gap5:+.1f}分"
        elif gap5 >= 2:
            signal = "🟡 短期偏强"
            detail = f"差距{gap5:+.1f}分，略高于5日均值"
        elif gap5 <= -5:
            signal = "🔴 短期向下"
            detail = f"当日({r['day_total']:.1f}) < 5日均值({r['day_5_avg']:.1f})，差距{gap5:+.1f}分"
        elif gap5 <= -2:
            signal = "🟠 短期偏弱"
            detail = f"差距{gap5:+.1f}分，略低于5日均值"
        else:
            signal = "⚪ 短期平稳"
            detail = f"差距{gap5:+.1f}分，与5日均值持平"
    
        print(f"  {signal:14} | {r['name']:12} ({r['code']}) | {detail}")
    
    # ==================== 数据日期标注 ====================
    print("\n" + "=" * 80)
    print("【数据日期标注】")
    print("=" * 80)
    
    all_dates = [r['date'] for r in results]
    if all_dates:
        date_counts = {}
        for d in all_dates:
            date_str = d.strftime('%Y-%m-%d')
            date_counts[date_str] = date_counts.get(date_str, 0) + 1
    
        sorted_dates = sorted(date_counts.items(), key=lambda x: x[1], reverse=True)
    
        print(f"📅 本次评估共涉及 {len(all_dates)} 只ETF")
        print(f"📊 日期分布:")
        for date_str, count in sorted_dates:
            print(f"   • {date_str}: {count} 只ETF")
    
        main_date = sorted_dates[0][0]
        latest_date = max(all_dates)
        days_ago = (datetime.now() - latest_date).days
        if days_ago == 0:
            freshness = "✅ 今日数据"
        elif days_ago <= 1:
            freshness = "✅ 昨日数据"
        elif days_ago <= 3:
            freshness = "⚠️ 3天前数据"
        elif days_ago <= 7:
            freshness = "⚠️ 一周前数据"
        else:
            freshness = "❌ 数据较旧 (>7天)"
    
        print(f"\n✅ 主要评估日期: {main_date} (共 {sorted_dates[0][1]} 只ETF)")
        print(f"📌 数据新鲜度: {freshness} (最新: {latest_date.strftime('%Y-%m-%d')})")
    
    # ==================== 投资建议 ====================
    print("\n" + "=" * 80)
    print("【投资建议】")
    print("=" * 80)
    
    for etf_type, group in type_groups.items():
        strong = [r for r in group if r['day_total'] >= 60]
        watch = [r for r in group if 45 <= r['day_total'] < 60]
        avoid = [r for r in group if r['day_total'] < 45]
    
        print(f"\n📁 {etf_type}ETF:")
        if strong:
            print(f"  🟢 重点关注:")
            for r in strong:
                avg5_str = f"{r['day_5_avg']:.1f}" if r['day_5_avg'] is not None else "N/A"
                print(
                    f"     • {r['name']} ({r['code']}) - 当日{r['day_total']:.1f}分 | 5日均值{avg5_str}分 | 30日{r['month_total']:.1f}分 | 差距{r['gap']:+.1f}")
        if watch:
            print(f"  🟡 观察等待:")
            for r in watch:
                avg5_str = f"{r['day_5_avg']:.1f}" if r['day_5_avg'] is not None else "N/A"
                print(
                    f"     • {r['name']} ({r['code']}) - 当日{r['day_total']:.1f}分 | 5日均值{avg5_str}分 | 30日{r['month_total']:.1f}分 | 差距{r['gap']:+.1f}")
        if avoid:
            print(f"  🔴 回避或谨慎:")
            for r in avoid:
                avg5_str = f"{r['day_5_avg']:.1f}" if r['day_5_avg'] is not None else "N/A"
                print(
                    f"     • {r['name']} ({r['code']}) - 当日{r['day_total']:.1f}分 | 5日均值{avg5_str}分 | 30日{r['month_total']:.1f}分 | 差距{r['gap']:+.1f}")
    
    print("\n" + "=" * 80)
    print("⚠️  免责声明：本报告仅供参考，不构成投资建议。")
    
    # ==================== 导出Excel ====================
    print("\n正在导出Excel...")
    
    export_data = []
    for r in sorted_results:
        export_data.append({
            '评估日期': r['date'].strftime('%Y-%m-%d'),
            '类型': r['type'],
            'ETF名称': r['name'],
            '代码': r['code'],
            '当日总分': r['day_total'],
            '30日总分': r['month_total'],
            '当日-30日差距': r['gap'],
            '当日趋势方向': r['day_trend'],
            '当日趋势强度': r['day_strength'],
            '当日动量': r['day_momentum'],
            '当日风险': r['day_risk'],
            '当日资金': r['day_fund'],
            '30日趋势方向': r['month_trend'],
            '30日趋势强度': r['month_strength'],
            '30日动量': r['month_momentum'],
            '30日风险': r['month_risk'],
            '30日资金': r['month_fund'],
            '5日均值评分': r.get('day_5_avg', 'N/A'),
            '当日-5日均值差距': r.get('gap_5', 'N/A'),
        })
    
    export_df = pd.DataFrame(export_data)
    today_str = datetime.now().strftime('%Y%m%d')
    filename = f'ETF评分报告_{TARGET_DATE}.xlsx'
    
    try:
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            export_df.to_excel(writer, sheet_name='综合评分', index=False)
    
            type_summary = export_df.groupby('类型').agg({
                'ETF名称': 'count',
                '当日总分': 'mean',
                '30日总分': 'mean',
                '当日-30日差距': 'mean'
            }).rename(columns={'ETF名称': '数量'}).round(2)
            type_summary.to_excel(writer, sheet_name='类型汇总')
    
            gap_df = export_df[['ETF名称', '代码', '类型', '当日总分', '30日总分', '当日-30日差距']].copy()
            gap_df = gap_df.sort_values('当日-30日差距', ascending=False)
            gap_df.to_excel(writer, sheet_name='拐点信号', index=False)
    
        print(f"✅ Excel已导出: {filename}")
    except Exception as e:
        print(f"❌ Excel导出失败: {e}")
    
    # ==================== 可视化 ====================
    print("\n正在生成图表...")
    
    try:
        fig, axes = plt.subplots(3, 2, figsize=(16, 22))
    
        # 图1：当日 vs 30日 总分对比柱状图
        ax1 = axes[0, 0]
        names = [r['name'] for r in sorted_results]
        x = np.arange(len(names))
        width = 0.35
    
        day_scores = [r['day_total'] for r in sorted_results]
        month_scores = [r['month_total'] for r in sorted_results]
    
        bars1 = ax1.bar(x - width / 2, day_scores, width, label='当日评分', color='#1f77b4', alpha=0.8)
        bars2 = ax1.bar(x + width / 2, month_scores, width, label='30日评分', color='#ff7f0e', alpha=0.8)
    
        for i, r in enumerate(sorted_results):
            gap = r['gap']
            color = 'green' if gap > 0 else 'red'
            ax1.annotate(f'{gap:+.1f}', (i, max(r['day_total'], r['month_total']) + 2),
                         ha='center', va='bottom', fontsize=8, color=color, fontweight='bold')
    
        ax1.axhline(y=60, color='green', linestyle='--', linewidth=1, alpha=0.7, label='强势线(60)')
        ax1.axhline(y=45, color='orange', linestyle='--', linewidth=1, alpha=0.7, label='震荡线(45)')
        ax1.set_xlabel('ETF')
        ax1.set_ylabel('评分')
        ax1.set_title('当日评分 vs 30日评分对比')
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, rotation=15, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
        # 图2：当日评分象限
        ax2 = axes[0, 1]
        for r in sorted_results:
            color = 'green' if r['day_total'] >= 60 else 'orange' if r['day_total'] >= 45 else 'red'
            ax2.scatter(r['day_trend'], r['day_strength'], s=120, c=color, alpha=0.7)
            ax2.annotate(r['name'].replace('ETF', ''),
                         (r['day_trend'], r['day_strength']),
                         fontsize=8, ha='center', va='bottom')
    
        ax2.axhline(y=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax2.axvline(x=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax2.set_xlabel('当日趋势方向评分')
        ax2.set_ylabel('当日趋势强度评分')
        ax2.set_title('当日评分象限（趋势方向 vs 趋势强度）')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 105)
        ax2.set_ylim(0, 105)
    
        # 图3：30日评分象限
        ax3 = axes[1, 0]
        for r in sorted_results:
            color = 'green' if r['month_total'] >= 60 else 'orange' if r['month_total'] >= 45 else 'red'
            ax3.scatter(r['month_trend'], r['month_strength'], s=120, c=color, alpha=0.7)
            ax3.annotate(r['name'].replace('ETF', ''),
                         (r['month_trend'], r['month_strength']),
                         fontsize=8, ha='center', va='bottom')
    
        ax3.axhline(y=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax3.axvline(x=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax3.set_xlabel('30日趋势方向评分')
        ax3.set_ylabel('30日趋势强度评分')
        ax3.set_title('30日评分象限（趋势方向 vs 趋势强度）')
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, 105)
        ax3.set_ylim(0, 105)
    
        # 图4：趋势评分 vs 资金评分对比
        ax4 = axes[1, 1]
        for r in sorted_results:
            color = 'green' if r['day_total'] >= 60 else 'orange' if r['day_total'] >= 45 else 'red'
            ax4.scatter(r['day_trend'], r['day_fund'], s=150, c=color, alpha=0.7,
                        edgecolors='black', linewidth=0.5)
            ax4.annotate(r['name'].replace('ETF', ''),
                         (r['day_trend'], r['day_fund']),
                         fontsize=8, ha='center', va='bottom')
    
        ax4.axhline(y=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax4.axvline(x=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax4.set_xlabel('趋势方向评分')
        ax4.set_ylabel('资金评分')
        ax4.set_title('趋势评分 vs 资金评分对比')
        ax4.grid(True, alpha=0.3)
        ax4.set_xlim(0, 105)
        ax4.set_ylim(0, 105)
    
        # 图5：短期 vs 中期 四象限散点图（当日-5日均值 vs 当日-30日差距）
        ax5 = axes[2, 0]
        valid_5 = [r for r in sorted_results if r.get('day_5_avg') is not None]
        if valid_5:
            for r in sorted_results:
                if r.get('day_5_avg') is None:
                    continue
                # 颜色：右上(短期强+中期强)绿，左上(短期弱+中期强)黄，右下(短期强+中期弱)橙，左下(短期弱+中期弱)红
                if r['gap_5'] >= 0 and r['gap'] >= 0:
                    color = 'green'
                elif r['gap_5'] < 0 and r['gap'] >= 0:
                    color = 'orange'
                elif r['gap_5'] >= 0 and r['gap'] < 0:
                    color = 'yellow'
                else:
                    color = 'red'
                ax5.scatter(r['gap_5'], r['gap'], s=150, c=color, alpha=0.7,
                            edgecolors='black', linewidth=0.5)
                ax5.annotate(r['name'].replace('ETF', ''),
                             (r['gap_5'], r['gap']),
                             fontsize=8, ha='center', va='bottom')
    
            ax5.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
            ax5.axvline(x=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
            ax5.set_xlabel('当日-5日均值差距 (短期)')
            ax5.set_ylabel('当日-30日差距 (中期)')
            ax5.set_title('短期 vs 中期 四象限（右下=短期强中期弱，左上=短期弱中期强）')
            ax5.grid(True, alpha=0.3)
        else:
            ax5.text(0.5, 0.5, '5日均值数据不足', ha='center', va='center',
                     transform=ax5.transAxes, fontsize=14, color='gray')
            ax5.set_title('短期 vs 中期 四象限（数据不足）')
    
        # 隐藏空子图
        axes[2, 1].set_visible(False)
    
        plt.tight_layout()
        plt.show()
        print("  ✅ 图表显示完成")
    
    except Exception as e:
        print(f"  ❌ 图表生成失败: {e}")
    
    print("\n✅ 评估完成！")
