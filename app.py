# -*- coding: utf-8 -*-
"""
ETF综合状态评分系统 - Streamlit 图形化界面
基于 etf评分系统第三版.py 的核心评分逻辑
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，避免 Tk 线程冲突；必须在主模块 import 前设置（先到先得）
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
import importlib.util
import os

warnings.filterwarnings('ignore')

# ==================== 缓存目录 ====================
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
os.makedirs(CACHE_DIR, exist_ok=True)

# ==================== 导入主模块 ====================
spec = importlib.util.spec_from_file_location(
    "etf_scorer",
    r"C:\Users\jyb\PyCharmMiscProject\etf评分系统第三版.py"
)
etf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(etf)

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="ETF综合评分系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 ETF 综合状态评分系统")
st.caption("五维度评分：趋势方向35% + 趋势强度20% + 动量15% + 风险15% + 资金15%")

# ==================== Session State 初始化 ====================
if 'selected_etf_label' not in st.session_state:
    st.session_state.selected_etf_label = None
if 'run_clicked' not in st.session_state:
    st.session_state.run_clicked = False
# 权重值：用独立 key，不绑定到 slider widget key，确保重置按钮可安全修改
for key, default in [('trend_val', 35), ('strength_val', 20), ('momentum_val', 15),
                     ('risk_val', 15), ('fund_val', 15)]:
    if key not in st.session_state:
        st.session_state[key] = default

# ==================== 侧边栏 ====================
with st.sidebar:
    st.header("⚙️ 配置")

    # Token 输入
    token = st.text_input(
        "Tushare Token",
        value="ec2kfc8EjTVFfBCt2enh6GPQBOXf7gmHE9vUi28bv3rdk020CiwdF0tI015c7d4f",
        type="password",
        help="输入你的 Tushare Pro Token"
    )

    # 日期选择
    st.subheader("📅 评估日期")
    target_date = st.date_input(
        "选择评估日期",
        value=datetime.strptime(etf.TARGET_DATE, '%Y%m%d'),
        max_value=datetime.now(),
        format="YYYY-MM-DD",
    )
    target_date_str = target_date.strftime('%Y%m%d')

    # ETF 类型筛选
    st.subheader("🔍 ETF 类型筛选")
    all_types = sorted(set(e['type'] for e in etf.ETF_LIST))
    selected_types = st.multiselect(
        "选择要显示的ETF类型",
        options=all_types,
        default=all_types,
    )

    # -------- 权重比例调节 --------
    st.divider()
    st.subheader("⚖️ 权重比例调节")

    # slider 使用独立 key（如 slider_trend_dir），不与 session_state 中的权重值 key 冲突
    # 重置按钮修改 session_state.trend_val 等，通过 st.rerun() 让 slider 重新以新 value 渲染
    col_w1, col_w2 = st.columns(2)
    with col_w1:
        w_trend_dir = st.slider(
            "趋势方向", 0, 100,
            st.session_state.trend_val, 5,
            format="%d%%", key="slider_trend_dir"
        )
        # 立即同步回 session_state（slider 有 key 时自动存入同名 key）
        st.session_state.trend_val = w_trend_dir

        w_trend_str = st.slider(
            "趋势强度", 0, 100,
            st.session_state.strength_val, 5,
            format="%d%%", key="slider_strength"
        )
        st.session_state.strength_val = w_trend_str

        w_momentum = st.slider(
            "动量", 0, 100,
            st.session_state.momentum_val, 5,
            format="%d%%", key="slider_momentum"
        )
        st.session_state.momentum_val = w_momentum

    with col_w2:
        w_risk = st.slider(
            "风险", 0, 100,
            st.session_state.risk_val, 5,
            format="%d%%", key="slider_risk"
        )
        st.session_state.risk_val = w_risk

        w_fund = st.slider(
            "资金", 0, 100,
            st.session_state.fund_val, 5,
            format="%d%%", key="slider_fund"
        )
        st.session_state.fund_val = w_fund

    weight_sum = w_trend_dir + w_trend_str + w_momentum + w_risk + w_fund
    weights_valid = (weight_sum == 100)

    if not weights_valid:
        st.warning(f"⚠️ 权重总和 = {weight_sum}%，必须等于 100% 才能开始评估")
    else:
        st.success(f"✅ 权重总和 = 100%")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🔄 恢复默认比例", width='stretch'):
            st.session_state.trend_val = 35
            st.session_state.strength_val = 20
            st.session_state.momentum_val = 15
            st.session_state.risk_val = 15
            st.session_state.fund_val = 15
            st.rerun()

    # 运行按钮
    st.divider()
    with col_btn2:
        run_disabled = not weights_valid
    run_btn = st.button("🚀 开始评估", type="primary", disabled=run_disabled, width='stretch')
    if run_btn:
        st.session_state.run_clicked = True
    if not st.session_state.run_clicked:
        st.info("👆 点击上方按钮开始评估")

    st.divider()
    st.caption(f"均线系统：MA5 / MA10 / MA20")
    st.caption(f"回看天数：{etf.LOOKBACK_DAYS}天")


# ==================== 缓存读写 ====================
def get_cache_path(date_str):
    return os.path.join(CACHE_DIR, f'ETF评分_{date_str}.csv')


def load_from_cache(date_str):
    cache_path = get_cache_path(date_str)
    if os.path.exists(cache_path):
        try:
            df = pd.read_csv(cache_path, encoding='utf-8-sig')
            records = df.to_dict('records')
            # 将 'N/A' 字符串还原为 None
            for rec in records:
                for k in ['day_5_avg', 'gap_5']:
                    if k in rec and rec[k] == 'N/A':
                        rec[k] = None
                if 'date' in rec and isinstance(rec['date'], str):
                    rec['date'] = pd.to_datetime(rec['date'])
            return records
        except Exception:
            return None
    return None


def save_to_cache(results, date_str):
    """将评估结果保存为 CSV 缓存"""
    cache_path = get_cache_path(date_str)
    save_columns = [
        'date', 'type', 'name', 'code',
        'day_total', 'day_5_avg', 'month_total', 'gap',
        'day_trend', 'day_strength', 'day_momentum', 'day_risk', 'day_fund',
        'month_trend', 'month_strength', 'month_momentum', 'month_risk', 'month_fund',
        'gap_5', 'status', 'suggestion', 'price', 'ma5', 'ma10', 'ma20', 'adx', 'dif', 'dea'
    ]
    export = []
    for r in results:
        row = {}
        for col in save_columns:
            val = r.get(col)
            if col == 'date' and isinstance(val, pd.Timestamp):
                val = val.strftime('%Y-%m-%d')
            row[col] = val
        export.append(row)
    df = pd.DataFrame(export)
    df.to_csv(cache_path, index=False, encoding='utf-8-sig')


# ==================== 缓存数据获取 ====================
@st.cache_data(ttl=3600, show_spinner=False)
def compute_all_scores(token, target_date_str, weights_dict):
    """获取数据并计算所有ETF的评分（结果缓存1小时，按 token+日期+权重 作为缓存键）"""
    import tinyshare as ts

    # 重新初始化 Tushare
    ts.set_token(token)
    new_pro = ts.pro_api()
    etf.pro = new_pro

    # 更新日期
    lookback = etf.LOOKBACK_DAYS
    start_date = (datetime.strptime(target_date_str, '%Y%m%d') - timedelta(days=lookback * 3)).strftime('%Y%m%d')
    etf.START_DATE = start_date
    etf.END_DATE = target_date_str

    # 获取基准数据
    benchmark_df = etf.get_benchmark_data()

    results = []
    for etf_info in etf.ETF_LIST:
        code = etf_info['code']
        name = etf_info['name']
        etf_type = etf_info['type']

        df = etf.get_etf_data(code, start_date, target_date_str)
        if df is None or len(df) < lookback:
            continue

        df = etf.calc_indicators(df)

        day_score = etf.score_single_day(df, benchmark_df, weights_dict)
        month_score = etf.score_30day(df, benchmark_df, weights_dict)

        if day_score is None or month_score is None:
            continue

        gap = day_score['total_score'] - month_score['total_score']

        # 5日均值
        history_scores = etf.score_single_day_history(df, benchmark_df, weights_dict)
        if history_scores is not None and len(history_scores) >= 5:
            day_5_avg = round(history_scores.tail(5)['total_score'].mean(), 1)
            gap_5 = round(day_score['total_score'] - day_5_avg, 1)
        else:
            day_5_avg = None
            gap_5 = None

        # 状态判断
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

    # 保存到本地 CSV 缓存
    save_to_cache(results, target_date_str)

    return results


# ==================== 主界面逻辑 ====================
if not st.session_state.run_clicked:
    st.info("👈 请在左侧边栏配置参数后点击 **开始评估**")
    st.stop()

# 构建权重字典
weights_dict = {
    'trend_direction': w_trend_dir / 100.0,
    'trend_strength': w_trend_str / 100.0,
    'momentum': w_momentum / 100.0,
    'risk': w_risk / 100.0,
    'fund_flow': w_fund / 100.0,
}
is_default_weights = (weights_dict == etf.DEFAULT_WEIGHTS)

# 先检查本地 CSV 缓存
cached = load_from_cache(target_date_str)
if cached is not None:
    all_results = cached
    data_source = "📦 缓存"
else:
    data_source = "📡 实时评估"
    # 显示加载状态
    try:
        with st.spinner("🔄 正在获取数据并计算评分..."):
            all_results = compute_all_scores(token, target_date_str, weights_dict)
    except Exception as e:
        st.error(f"❌ 数据加载失败：{e}")
        st.stop()

if not all_results:
    st.error("❌ 未能获取到任何ETF数据，请检查 Token 或日期是否正确。")
    st.stop()

# 按类型筛选
filtered_results = [r for r in all_results if r['type'] in selected_types]
if not filtered_results:
    st.warning("⚠️ 所选类型无数据，请调整ETF类型筛选。")
    st.stop()

# 按当日总分排序
sorted_results = sorted(filtered_results, key=lambda x: x['day_total'], reverse=True)

# ==================== 顶部概览指标 ====================
st.divider()
st.subheader("📈 概览")

col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
with col1:
    main_date = sorted_results[0]['date']
    if isinstance(main_date, pd.Timestamp):
        main_date = main_date.strftime('%Y-%m-%d')
    st.metric("📅 数据日期", main_date)
with col2:
    st.metric("📊 ETF总数", len(sorted_results))
with col3:
    strong_count = sum(1 for r in sorted_results if r['day_total'] >= 60)
    st.metric("🟢 强势(≥60)", strong_count)
with col4:
    watch_count = sum(1 for r in sorted_results if 45 <= r['day_total'] < 60)
    st.metric("🟡 观察(45-60)", watch_count)
with col5:
    weak_count = sum(1 for r in sorted_results if r['day_total'] < 45)
    st.metric("🔴 弱势(<45)", weak_count)
with col6:
    avg_score = np.mean([r['day_total'] for r in sorted_results])
    st.metric("📊 平均分", f"{avg_score:.1f}")
with col7:
    st.metric("📡 数据来源", data_source)

# 非默认权重时显示提示
if not is_default_weights:
    w_labels = f"趋势{w_trend_dir}% 强度{w_trend_str}% 动量{w_momentum}% 风险{w_risk}% 资金{w_fund}%"
    st.info(f"⚖️ 当前使用自定义权重：{w_labels}")

# ==================== Tab 切换 ====================
tab1, tab2, tab3, tab4 = st.tabs([
    "🏆 综合排名",
    "🔍 详细诊断",
    "🔄 拐点检测",
    "📈 图表分析",
])

# ==================== Tab1: 综合排名 ====================
with tab1:
    st.subheader("🏆 ETF 综合排名（按当日总分排序）")

    # 构建表格数据
    table_data = []
    for i, r in enumerate(sorted_results, 1):
        r_date = r['date']
        if isinstance(r_date, pd.Timestamp):
            r_date = r_date.strftime('%Y-%m-%d')
        table_data.append({
            '排名': i,
            '类型': r['type'],
            'ETF名称': r['name'],
            '代码': r['code'],
            '当日总分': r['day_total'],
            '5日均值': r['day_5_avg'] if r['day_5_avg'] is not None else 'N/A',
            '30日总分': r['month_total'],
            '差距': r['gap'],
            '当日趋势': r['day_trend'],
            '当日强度': r['day_strength'],
            '当日动量': r['day_momentum'],
            '当日风险': r['day_risk'],
            '当日资金': r['day_fund'],
            '数据日期': r_date,
        })

    df_display = pd.DataFrame(table_data)

    # 使用 st.dataframe 并设置列配置实现条件格式
    def color_day_total(val):
        if isinstance(val, (int, float)):
            if val >= 60:
                return 'background-color: #d4edda; color: #155724; font-weight: bold'
            elif val >= 45:
                return 'background-color: #fff3cd; color: #856404'
            else:
                return 'background-color: #f8d7da; color: #721c24'
        return ''

    def color_gap(val):
        if isinstance(val, (int, float)):
            if val >= 8:
                return 'color: #28a745; font-weight: bold'
            elif val <= -8:
                return 'color: #dc3545; font-weight: bold'
            elif val >= 4:
                return 'color: #17a2b8'
            elif val <= -4:
                return 'color: #fd7e14'
        return ''

    styled = df_display.style \
        .map(color_day_total, subset=['当日总分']) \
        .map(color_gap, subset=['差距']) \
        .format({
            '当日总分': '{:.1f}',
            '30日总分': '{:.1f}',
            '差距': '{:+.1f}',
            '当日趋势': '{:.1f}',
            '当日强度': '{:.1f}',
            '当日动量': '{:.1f}',
            '当日风险': '{:.1f}',
            '当日资金': '{:.1f}',
        }, na_rep='N/A')

    st.dataframe(styled, width='stretch', hide_index=True, height=600)

    # 导出按钮
    csv = df_display.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        label="📥 导出 CSV",
        data=csv,
        file_name=f"ETF评分排名_{target_date_str}.csv",
        mime="text/csv",
    )

# ==================== Tab2: 详细诊断 ====================
with tab2:
    st.subheader("🔍 ETF 详细诊断")

    # 选择 ETF —— 用 session_state 保持切换后不跳回
    etf_names = [f"{r['name']} ({r['code']})" for r in sorted_results]
    default_idx = 0
    if st.session_state.selected_etf_label is not None and st.session_state.selected_etf_label in etf_names:
        default_idx = etf_names.index(st.session_state.selected_etf_label)
    selected_etf = st.selectbox(
        "选择要查看的 ETF",
        etf_names,
        index=default_idx,
        key="tab2_etf_select"
    )
    st.session_state.selected_etf_label = selected_etf

    if selected_etf:
        # 找到对应的 result
        r = next((x for x in sorted_results if f"{x['name']} ({x['code']})" == selected_etf), None)
        if r:
            # 均线状态
            if r['ma5'] > r['ma20'] > r['ma10']:
                ma_status = "✅ 多头排列"
            else:
                ma_status = "❌ 非多头"

            # ADX 状态
            if not pd.isna(r['adx']):
                if r['adx'] > 25:
                    adx_status = "强势"
                elif r['adx'] < 20:
                    adx_status = "弱势"
                else:
                    adx_status = "中性"
            else:
                adx_status = "N/A"

            # MACD 状态
            if not pd.isna(r['dif']) and not pd.isna(r['dea']):
                macd_status = "🟢 金叉" if r['dif'] > r['dea'] else "🔴 死叉"
            else:
                macd_status = "N/A"

            # 价格偏离
            if r['price'] > r['ma20']:
                deviation = (r['price'] - r['ma20']) / r['ma20'] * 100
                price_line = f"价格({r['price']:.3f}) > MA20({r['ma20']:.3f}) 偏离 +{deviation:.1f}%"
            else:
                deviation = (r['ma20'] - r['price']) / r['ma20'] * 100
                price_line = f"价格({r['price']:.3f}) < MA20({r['ma20']:.3f}) 偏离 -{deviation:.1f}%"

            # 5日均值信息
            avg5_info = f"{r['day_5_avg']:.1f}分" if r['day_5_avg'] is not None else "N/A"
            gap5_info = f"{r['gap_5']:+.1f}分" if r['gap_5'] is not None else "N/A"

            # 用两列布局展示
            col_left, col_right = st.columns([1, 1])

            with col_left:
                st.markdown(f"### {r['status']}")
                st.markdown(f"**{r['name']}** ({r['code']})")
                st.markdown(f"*{r['suggestion']}*")

                st.divider()
                st.metric("当日总分", f"{r['day_total']:.1f}", delta=f"{r['gap']:+.1f} vs 30日")
                st.metric("30日总分", f"{r['month_total']:.1f}")
                if r['day_5_avg'] is not None:
                    st.metric("5日均值", f"{r['day_5_avg']:.1f}", delta=f"{r['gap_5']:+.1f} vs 当日")

                st.divider()
                r_date = r['date']
                if isinstance(r_date, pd.Timestamp):
                    r_date = r_date.strftime('%Y-%m-%d')
                st.caption(f"📅 数据日期: {r_date}")
                st.caption(f"💰 最新价格: {r['price']:.3f}")

            with col_right:
                # 五维度雷达图
                categories = ['趋势方向', '趋势强度', '动量', '风险', '资金']
                day_values = [r['day_trend'], r['day_strength'], r['day_momentum'], r['day_risk'], r['day_fund']]
                month_values = [r['month_trend'], r['month_strength'], r['month_momentum'], r['month_risk'], r['month_fund']]

                fig_radar, ax_radar = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))

                angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
                day_values += day_values[:1]
                month_values += month_values[:1]
                angles += angles[:1]

                ax_radar.fill(angles, day_values, alpha=0.25, color='#1f77b4', label='当日评分')
                ax_radar.plot(angles, day_values, color='#1f77b4', linewidth=2)
                ax_radar.fill(angles, month_values, alpha=0.25, color='#ff7f0e', label='30日评分')
                ax_radar.plot(angles, month_values, color='#ff7f0e', linewidth=2)

                ax_radar.set_xticks(angles[:-1])
                ax_radar.set_xticklabels(categories, fontsize=10)
                ax_radar.set_ylim(0, 110)
                ax_radar.set_yticks([20, 40, 60, 80, 100])
                ax_radar.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=7)
                ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
                ax_radar.set_title('五维度评分雷达图', pad=20)

                try:
                    st.pyplot(fig_radar)
                except Exception as e:
                    st.error(f"雷达图渲染失败：{e}")
                plt.close(fig_radar)

            # 详细诊断信息
            st.divider()
            st.markdown("### 📋 技术诊断")

            # 使用列布局展示诊断项
            diag_col1, diag_col2 = st.columns(2)

            with diag_col1:
                st.markdown(f"**均线排列**: MA5({r['ma5']:.3f}) > MA20({r['ma20']:.3f}) > MA10({r['ma10']:.3f}) {ma_status}")
                st.markdown(f"**ADX强度**: ADX={r['adx']:.1f} ({adx_status})")
                st.markdown(f"**MACD**: DIF({r['dif']:.4f}) > DEA({r['dea']:.4f}) {macd_status}")

            with diag_col2:
                st.markdown(f"**价格位置**: {price_line}")
                st.markdown(f"**当日-30日差距**: {r['gap']:+.1f}分")
                st.markdown(f"**当日-5日均值差距**: {gap5_info}")

            # 差距颜色指示
            gap5_val = r['gap_5']
            if gap5_val is not None:
                if gap5_val >= 4:
                    gap5_color = "🟢"
                elif gap5_val <= -4:
                    gap5_color = "🔴"
                else:
                    gap5_color = "⚪"
                st.caption(f"短期信号: {gap5_color}")

# ==================== Tab3: 拐点检测 ====================
with tab3:
    st.subheader("🔄 拐点信号检测")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 📊 中期拐点（当日 vs 30日）")
        st.caption("差距 ≥ +8 向上拐点 | ≤ -8 向下拐点")

        pivot_data = []
        for r in sorted_results:
            gap = r['gap']
            if gap >= 8:
                signal = "🟢 向上拐点"
            elif gap >= 4:
                signal = "🟡 潜在向上拐点"
            elif gap <= -8:
                signal = "🔴 向下拐点"
            elif gap <= -4:
                signal = "🟠 潜在向下拐点"
            else:
                signal = "⚪ 无明显拐点"
            pivot_data.append({
                '信号': signal,
                'ETF': r['name'],
                '代码': r['code'],
                '当日总分': round(r['day_total'], 1),
                '30日总分': round(r['month_total'], 1),
                '差距': round(r['gap'], 1),
            })

        df_pivot = pd.DataFrame(pivot_data)
        st.dataframe(df_pivot, width='stretch', hide_index=True, height=500)

    with col_right:
        st.markdown("### ⚡ 短期拐点（当日 vs 5日均值）")
        st.caption("差距 ≥ +5 短期向上 | ≤ -5 短期向下")

        short_pivot_data = []
        for r in sorted_results:
            gap5 = r.get('gap_5')
            if gap5 is None:
                signal = "⚪ 数据不足"
            elif gap5 >= 5:
                signal = "🟢 短期向上"
            elif gap5 >= 2:
                signal = "🟡 短期偏强"
            elif gap5 <= -5:
                signal = "🔴 短期向下"
            elif gap5 <= -2:
                signal = "🟠 短期偏弱"
            else:
                signal = "⚪ 短期平稳"
            short_pivot_data.append({
                '信号': signal,
                'ETF': r['name'],
                '代码': r['code'],
                '当日总分': round(r['day_total'], 1),
                '5日均值': round(r['day_5_avg'], 1) if r['day_5_avg'] is not None else 'N/A',
                '差距': round(r['gap_5'], 1) if r['gap_5'] is not None else 'N/A',
            })

        df_short = pd.DataFrame(short_pivot_data)
        st.dataframe(df_short, width='stretch', hide_index=True, height=500)

    # 综合对比表
    st.divider()
    st.markdown("### 📋 双维度对比总览")

    compare_data = []
    for r in sorted_results:
        gap30 = r['gap']
        gap5 = r.get('gap_5')
        if gap5 is None:
            assessment = "N/A"
        elif gap5 >= 0 and gap30 >= 0:
            assessment = "短期中期均走强 ⬆️⬆️"
        elif gap5 < 0 and gap30 >= 0:
            assessment = "短期回落中期强势 ⬇️⬆️"
        elif gap5 >= 0 and gap30 < 0:
            assessment = "短期反弹中期疲软 ⬆️⬇️"
        else:
            assessment = "短期中期均走弱 ⬇️⬇️"

        compare_data.append({
            'ETF': r['name'],
            '代码': r['code'],
            '类型': r['type'],
            '当日总分': round(r['day_total'], 1),
            '5日均值': round(r['day_5_avg'], 1) if r['day_5_avg'] is not None else 'N/A',
            '30日总分': round(r['month_total'], 1),
            '短期差距(5日)': round(gap5, 1) if gap5 is not None else 'N/A',
            '中期差距(30日)': round(gap30, 1),
            '综合判断': assessment,
        })

    df_compare = pd.DataFrame(compare_data)
    st.dataframe(df_compare, width='stretch', hide_index=True, height=400)

# ==================== Tab4: 图表分析 ====================
with tab4:
    st.subheader("📈 图表分析")

    # 使用 matplotlib 生成图表
    fig, axes = plt.subplots(3, 2, figsize=(14, 18))
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Heiti SC']
    plt.rcParams['axes.unicode_minus'] = False

    names = [r['name'] for r in sorted_results]
    x = np.arange(len(names))

    # ===== 图1：当日 vs 30日 总分对比 =====
    ax1 = axes[0, 0]
    width = 0.35
    day_scores = [r['day_total'] for r in sorted_results]
    month_scores = [r['month_total'] for r in sorted_results]

    ax1.bar(x - width / 2, day_scores, width, label='当日评分', color='#1f77b4', alpha=0.8)
    ax1.bar(x + width / 2, month_scores, width, label='30日评分', color='#ff7f0e', alpha=0.8)

    for i, r in enumerate(sorted_results):
        gap = r['gap']
        color = 'green' if gap > 0 else 'red'
        ax1.annotate(f'{gap:+.1f}', (i, max(r['day_total'], r['month_total']) + 2),
                     ha='center', va='bottom', fontsize=7, color=color, fontweight='bold')

    ax1.axhline(y=60, color='green', linestyle='--', linewidth=1, alpha=0.7, label='强势线(60)')
    ax1.axhline(y=45, color='orange', linestyle='--', linewidth=1, alpha=0.7, label='震荡线(45)')
    ax1.set_xlabel('ETF')
    ax1.set_ylabel('评分')
    ax1.set_title('当日评分 vs 30日评分对比')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=30, ha='right', fontsize=7)
    ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.3)

    # ===== 图2：当日评分象限 =====
    ax2 = axes[0, 1]
    for r in sorted_results:
        color = 'green' if r['day_total'] >= 60 else 'orange' if r['day_total'] >= 45 else 'red'
        ax2.scatter(r['day_trend'], r['day_strength'], s=100, c=color, alpha=0.7)
        ax2.annotate(r['name'].replace('ETF', ''), (r['day_trend'], r['day_strength']),
                     fontsize=7, ha='center', va='bottom')

    ax2.axhline(y=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax2.axvline(x=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax2.set_xlabel('当日趋势方向评分')
    ax2.set_ylabel('当日趋势强度评分')
    ax2.set_title('当日评分象限（趋势方向 vs 趋势强度）')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 115)
    ax2.set_ylim(0, 115)

    # ===== 图3：30日评分象限 =====
    ax3 = axes[1, 0]
    for r in sorted_results:
        color = 'green' if r['month_total'] >= 60 else 'orange' if r['month_total'] >= 45 else 'red'
        ax3.scatter(r['month_trend'], r['month_strength'], s=100, c=color, alpha=0.7)
        ax3.annotate(r['name'].replace('ETF', ''), (r['month_trend'], r['month_strength']),
                     fontsize=7, ha='center', va='bottom')

    ax3.axhline(y=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax3.axvline(x=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax3.set_xlabel('30日趋势方向评分')
    ax3.set_ylabel('30日趋势强度评分')
    ax3.set_title('30日评分象限（趋势方向 vs 趋势强度）')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, 115)
    ax3.set_ylim(0, 115)

    # ===== 图4：趋势 vs 资金评分 =====
    ax4 = axes[1, 1]
    for r in sorted_results:
        color = 'green' if r['day_total'] >= 60 else 'orange' if r['day_total'] >= 45 else 'red'
        ax4.scatter(r['day_trend'], r['day_fund'], s=130, c=color, alpha=0.7,
                    edgecolors='black', linewidth=0.5)
        ax4.annotate(r['name'].replace('ETF', ''), (r['day_trend'], r['day_fund']),
                     fontsize=7, ha='center', va='bottom')

    ax4.axhline(y=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax4.axvline(x=50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax4.set_xlabel('趋势方向评分')
    ax4.set_ylabel('资金评分')
    ax4.set_title('趋势评分 vs 资金评分对比')
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(0, 115)
    ax4.set_ylim(0, 115)

    # ===== 图5：短期 vs 中期 四象限 =====
    ax5 = axes[2, 0]
    valid_5 = [r for r in sorted_results if r.get('day_5_avg') is not None]
    if valid_5:
        for r in sorted_results:
            if r.get('day_5_avg') is None:
                continue
            if r['gap_5'] >= 0 and r['gap'] >= 0:
                color = 'green'
            elif r['gap_5'] < 0 and r['gap'] >= 0:
                color = 'orange'
            elif r['gap_5'] >= 0 and r['gap'] < 0:
                color = 'gold'
            else:
                color = 'red'
            ax5.scatter(r['gap_5'], r['gap'], s=130, c=color, alpha=0.7,
                        edgecolors='black', linewidth=0.5)
            ax5.annotate(r['name'].replace('ETF', ''), (r['gap_5'], r['gap']),
                         fontsize=7, ha='center', va='bottom')

        ax5.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax5.axvline(x=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax5.set_xlabel('当日-5日均值差距 (短期)')
        ax5.set_ylabel('当日-30日差距 (中期)')
        ax5.set_title('短期 vs 中期 四象限')
        ax5.grid(True, alpha=0.3)
    else:
        ax5.text(0.5, 0.5, '5日均值数据不足', ha='center', va='center',
                 transform=ax5.transAxes, fontsize=14, color='gray')
        ax5.set_title('短期 vs 中期（数据不足）')

    # 隐藏空子图
    axes[2, 1].set_visible(False)

    plt.tight_layout()
    try:
        st.pyplot(fig)
    except Exception as e:
        st.error(f"图表渲染失败：{e}")
    plt.close(fig)

    # 导出
    st.caption("💡 提示：右键图表可保存图片")

# ==================== 页脚 ====================
st.divider()
st.caption(f"📡 数据来源：{data_source} | 权重：趋势{w_trend_dir}%/强度{w_trend_str}%/动量{w_momentum}%/风险{w_risk}%/资金{w_fund}%")
st.caption("⚠️ 免责声明：本报告仅供参考，不构成投资建议。数据基于 Tushare Pro。")
st.caption(f"✅ 评估完成 - 共 {len(sorted_results)} 只ETF | 数据日期：{main_date}")
