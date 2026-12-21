import io
import math
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

st.set_page_config(page_title="Terminal Analisis Saham BEI Lengkap", page_icon="📈", layout="wide")


class FinancialMetricsSchema(BaseModel):
    company_name: str = Field(description="Nama lengkap perusahaan tercatat di BEI")
    sector: str = Field(description="Sektor industri perusahaan")
    price: float = Field(description="Harga saham terbaru dalam IDR (angka saja)")
    shares: float = Field(description="Total jumlah saham beredar dalam lembar (angka penuh)")
    revenue: float = Field(description="Pendapatan usaha / revenue terbaru TTM atau disetahunkan dalam IDR penuh")
    gross_profit: float = Field(description="Laba kotor terbaru dalam IDR penuh")
    operating_income: float = Field(description="Laba usaha / EBIT terbaru dalam IDR penuh")
    net_income: float = Field(description="Laba bersih yang dapat diatribusikan ke pemilik entitas induk dalam IDR penuh")
    total_assets: float = Field(description="Total aset terbaru dalam IDR penuh")
    current_assets: float = Field(description="Total aset lancar terbaru dalam IDR penuh (0 jika perbankan)")
    current_liabilities: float = Field(description="Total liabilitas jangka pendek terbaru dalam IDR penuh (0 jika perbankan)")
    total_debt: float = Field(description="Total liabilitas atau total utang berbunga terbaru dalam IDR penuh")
    total_equity: float = Field(description="Total ekuitas terbaru dalam IDR penuh")
    ocf: float = Field(description="Arus kas bersih dari aktivitas operasi dalam IDR penuh")
    fcf: float = Field(description="Free Cash Flow dalam IDR penuh (0 jika tidak tersedia)")
    reported_per: float = Field(description="Rasio PER terkini emiten (0 jika negatif/tidak tersedia)")
    reported_pbv: float = Field(description="Rasio PBV terkini emiten (0 jika tidak tersedia)")
    hist_avg_per: float = Field(description="Perkiraan rata-rata PER historis 3-5 tahun (default 15.0)")
    hist_avg_pbv: float = Field(description="Perkiraan rata-rata PBV historis 3-5 tahun (default 1.5)")
    bandarmology_summary: str = Field(description="Ringkasan aktivitas broker summary, net foreign buy/sell, atau akumulasi/distribusi terbaru jika ditemukan di berita/situs pasar")
    period_note: str = Field(description="Periode laporan keuangan, misal: Q3 2026 TTM atau FY 2025")
    source_summary: str = Field(description="Ringkasan sumber data dari Google Search")


def get_latest_val(df: pd.DataFrame, keys: list[str]) -> float:
    if df is None or df.empty:
        return 0.0
    for key in keys:
        if key in df.index:
            series = df.loc[key].dropna()
            if not series.empty:
                return float(series.iloc[0])
    return 0.0


def get_ttm_val(q_df: pd.DataFrame, annual_df: pd.DataFrame, keys: list[str]) -> tuple[float, str]:
    """Menjumlahkan 4 kuartal terakhir (TTM) untuk Laba Rugi jika tersedia; fallback ke tahunan."""
    if q_df is not None and not q_df.empty:
        for key in keys:
            if key in q_df.index:
                series = q_df.loc[key].dropna()
                if len(series) >= 4:
                    latest_date = str(series.index[0])[:10]
                    return float(series.iloc[:4].sum()), f"TTM 4 Kuartal (s/d {latest_date})"
                elif len(series) > 0:
                    latest_date = str(series.index[0])[:10]
                    ann_val = get_latest_val(annual_df, keys)
                    if ann_val != 0.0:
                        return ann_val, f"Tahunan (Kuartalan terakhir {latest_date})"
                    annualized = float(series.iloc[0]) * 4
                    return annualized, f"Annualized Kuartal ({latest_date})"
    ann_val = get_latest_val(annual_df, keys)
    return ann_val, "Laporan Tahunan Terbaru"


def get_cashflow_safe(q_cf: pd.DataFrame, a_cf: pd.DataFrame, keys: list[str]) -> tuple[float, str]:
    """
    Khusus Arus Kas (Cash Flow) di emiten BEI:
    Laporan arus kas BEI sering bersifat kumulatif YTD (3M, 6M, 9M, 12M) dan Yahoo Finance
    sering hanya mengisi 2-3 kolom atau tidak memisahkan arus kas per 3 bulan secara konsisten.
    Maka:
    1) Cek data tahunan (annual cashflow) sebagai baseline terbersih.
    2) Cek kuartal terbaru: jika kuartal terbaru adalah Q4 (bulan 12) atau nilainya jauh lebih besar
       dari tahunan sebelumnya (menandakan YTD terbaru), gunakan nilai kuartal terbaru tersebut.
    3) Jika kuartal berurutan tidak kumulatif dan lengkap >= 4 kolom serta berbeda satu sama lain, jumlahkan 4 kuartal.
    """
    ann_val = get_latest_val(a_cf, keys)
    ann_date = ""
    if a_cf is not None and not a_cf.empty:
        for key in keys:
            if key in a_cf.index and not a_cf.loc[key].dropna().empty:
                ann_date = str(a_cf.loc[key].dropna().index[0])[:10]
                break

    if q_cf is not None and not q_cf.empty:
        for key in keys:
            if key in q_cf.index:
                series = q_cf.loc[key].dropna()
                if not series.empty:
                    latest_q_date = str(series.index[0])[:10]
                    latest_q_val = float(series.iloc[0])

                    # Jika tanggal kuartal terbaru lebih baru dari laporan tahunan
                    if ann_date and latest_q_date > ann_date:
                        # Cek apakah data kuartalan bersifat YTD (biasanya Q2/Q3 > Q1 sebelumnya, atau bulan 12 = Full Year)
                        if latest_q_date[5:7] == "12":
                            return latest_q_val, f"FY ({latest_q_date})"
                        # Jika ada >= 4 kuartal diskrit yang valid, pastikan tidak duplikat/YTD
                        if len(series) >= 4:
                            q4_vals = [float(x) for x in series.iloc[:4]]
                            # Deteksi jika nilai monotonik naik (indikasi YTD kumulatif BEI, bukan diskrit 3M)
                            is_monotonic_ytd = all(abs(q4_vals[i]) >= abs(q4_vals[i+1]) for i in range(len(q4_vals)-1)) and (len(set(q4_vals)) > 1)
                            if is_monotonic_ytd:
                                return latest_q_val, f"YTD s/d {latest_q_date}"
                            # Jika diskrit valid dan wajar dibanding tahunan (< 2.5x tahunan)
                            ttm_sum = sum(q4_vals)
                            if ann_val == 0 or (0.2 <= abs(ttm_sum / ann_val) <= 2.5):
                                return ttm_sum, f"TTM s/d {latest_q_date}"
                        # Fallback aman: gunakan laporan tahunan terakhir agar tidak terhitung ganda
                        if ann_val != 0.0:
                            return ann_val, f"Tahunan ({ann_date})"
                        return latest_q_val, f"Kuartal ({latest_q_date})"

    if ann_val != 0.0:
        return ann_val, f"Tahunan ({ann_date})" if ann_date else "Tahunan Terbaru"
    return 0.0, "-"


def get_latest_bs_val(q_df: pd.DataFrame, annual_df: pd.DataFrame, keys: list[str]) -> tuple[float, str]:
    """Mengambil posisi neraca (Balance Sheet) kuartal paling akhir yang tersedia."""
    if q_df is not None and not q_df.empty:
        for key in keys:
            if key in q_df.index:
                series = q_df.loc[key].dropna()
                if not series.empty:
                    latest_date = str(series.index[0])[:10]
                    return float(series.iloc[0]), latest_date
    return get_latest_val(annual_df, keys), "Tahunan"


@st.cache_data(ttl=900)
def fetch_price_history(ticker_raw: str, period: str = "1y") -> pd.DataFrame:
    clean = ticker_raw.strip().upper()
    yf_ticker = f"{clean}.JK" if (not clean.endswith(".JK") and len(clean) == 4) else clean
    stock = yf.Ticker(yf_ticker)
    hist = stock.history(period=period)
    if hist is None or hist.empty:
        return pd.DataFrame()
    return hist


@st.cache_data(ttl=900)
def fetch_via_yfinance_ttm(ticker_raw: str) -> dict:
    clean = ticker_raw.strip().upper()
    yf_ticker = f"{clean}.JK" if (not clean.endswith(".JK") and len(clean) == 4) else clean

    stock = yf.Ticker(yf_ticker)
    info = stock.info or {}

    price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose") or 0.0
    shares = info.get("sharesOutstanding") or 0.0
    market_cap = info.get("marketCap") or (price * shares)

    if price == 0 and not info.get("shortName"):
        raise ValueError(f"Kode saham '{yf_ticker}' tidak ditemukan di server Yahoo Finance.")

    q_inc = stock.quarterly_income_stmt
    a_inc = stock.income_stmt
    q_bal = stock.quarterly_balance_sheet
    a_bal = stock.balance_sheet
    q_cf = stock.quarterly_cashflow
    a_cf = stock.cashflow

    revenue, period_desc = get_ttm_val(q_inc, a_inc, ["Total Revenue", "Operating Revenue"])
    gross_profit, _ = get_ttm_val(q_inc, a_inc, ["Gross Profit"])
    operating_income, _ = get_ttm_val(q_inc, a_inc, ["Operating Income", "EBIT"])
    net_income, _ = get_ttm_val(q_inc, a_inc, ["Net Income", "Net Income Common Stockholders"])

    total_assets, bs_date = get_latest_bs_val(q_bal, a_bal, ["Total Assets"])
    current_assets, _ = get_latest_bs_val(q_bal, a_bal, ["Current Assets"])
    current_liabilities, _ = get_latest_bs_val(q_bal, a_bal, ["Current Liabilities"])
    total_debt, _ = get_latest_bs_val(q_bal, a_bal, ["Total Debt", "Total Liabilities Net Minority Interest"])
    total_equity, _ = get_latest_bs_val(q_bal, a_bal, ["Stockholders Equity", "Total Equity Gross Minority Interest"])

    # Gunakan fungsi khusus Arus Kas yang mencegah bug penjumlahan ganda YTD BEI
    ocf_keys = [
        "Operating Cash Flow",
        "Cash Flow From Continuing Operating Activities",
        "Total Cash From Operating Activities",
        "Net Cash Provided By Operating Activities",
    ]
    ocf, cf_period = get_cashflow_safe(q_cf, a_cf, ocf_keys)
    if ocf == 0.0 and info.get("operatingCashflow"):
        ocf = float(info.get("operatingCashflow"))
        cf_period = "Info TTM"

    fcf, _ = get_cashflow_safe(q_cf, a_cf, ["Free Cash Flow"])
    if fcf == 0.0:
        capex = get_cashflow_safe(q_cf, a_cf, ["Capital Expenditure", "Purchase Of PPE", "Capital Expenditures"])[0]
        if ocf != 0.0 and capex != 0.0:
            fcf = ocf - abs(capex)
        elif info.get("freeCashflow"):
            fcf = float(info.get("freeCashflow"))

    trailing_pe = float(info.get("trailingPE") or 0.0)
    forward_pe = float(info.get("forwardPE") or 0.0)
    price_to_book = float(info.get("priceToBook") or 0.0)

    suggested_per = round(forward_pe, 1) if 3.0 <= forward_pe <= 50.0 else (round(trailing_pe, 1) if 3.0 <= trailing_pe <= 35.0 else 15.0)
    suggested_pbv = round(price_to_book, 2) if 0.3 <= price_to_book <= 10.0 else 1.5

    return {
        "ticker": yf_ticker,
        "name": info.get("longName") or info.get("shortName") or yf_ticker,
        "sector": info.get("sector") or "-",
        "industry": info.get("industry") or "-",
        "price": float(price),
        "shares": float(shares),
        "market_cap": float(market_cap),
        "revenue": revenue,
        "gross_profit": gross_profit,
        "operating_income": operating_income,
        "net_income": net_income,
        "total_assets": total_assets,
        "current_assets": current_assets,
        "current_liabilities": current_liabilities,
        "total_debt": total_debt,
        "total_equity": total_equity,
        "ocf": ocf,
        "fcf": fcf,
        "cf_period": cf_period,
        "reported_per": trailing_pe,
        "reported_pbv": price_to_book,
        "suggested_per": suggested_per,
        "suggested_pbv": suggested_pbv,
        "bandarmology_summary": "Cek indikator Money Flow (CMF/MFI) & Akumulasi/Distribusi (OBV/VWAP) di bawah. Gunakan Koreksi Manual di atas jika ingin memperbarui angka rilis kuartalan terbaru.",
        "period_note": f"Laba Rugi: {period_desc} | Neraca: {bs_date} | Arus Kas: {cf_period}",
        "source_summary": "Yahoo Finance Kuartalan & Tahunan",
    }


@st.cache_data(ttl=900)
def fetch_via_google_search(ticker_raw: str, api_key: str) -> dict:
    if not api_key:
        raise ValueError("Masukkan Gemini API Key di menu samping (Sidebar) untuk menggunakan mode Google Search.")

    clean_code = ticker_raw.strip().upper().replace(".JK", "")
    client = genai.Client(api_key=api_key)

    prompt = (
        f"Cari data harga saham terbaru, rasio PER & PBV terkini, rata-rata PER & PBV historis 3-5 tahun, "
        f"ringkasan aliran dana asing (net foreign buy/sell) atau akumulasi/distribusi terbaru, serta laporan keuangan kuartalan terbaru (TTM 2026) "
        f"untuk emiten BEI kode: {clean_code}. "
        f"Gunakan Google Search dari sumber terpercaya seperti idx.co.id, IDN Financials, Stockbit, Kontan, atau CNBC Indonesia. "
        f"Pastikan semua angka keuangan dikonversi ke dalam satuan RUPIAH PENUH. Isi 0 jika tidak tersedia."
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[{"google_search": {}}],
            response_mime_type="application/json",
            response_schema=FinancialMetricsSchema,
            temperature=0.1,
        ),
    )

    parsed = json.loads(response.text)
    price = float(parsed.get("price", 0.0))
    shares = float(parsed.get("shares", 0.0))
    market_cap = price * shares

    hist_per = float(parsed.get("hist_avg_per") or 15.0)
    hist_pbv = float(parsed.get("hist_avg_pbv") or 1.5)

    return {
        "ticker": f"{clean_code}.JK",
        "name": parsed.get("company_name") or clean_code,
        "sector": parsed.get("sector") or "-",
        "industry": "BEI / IDX",
        "price": price,
        "shares": shares,
        "market_cap": market_cap,
        "revenue": float(parsed.get("revenue", 0.0)),
        "gross_profit": float(parsed.get("gross_profit", 0.0)),
        "operating_income": float(parsed.get("operating_income", 0.0)),
        "net_income": float(parsed.get("net_income", 0.0)),
        "total_assets": float(parsed.get("total_assets", 0.0)),
        "current_assets": float(parsed.get("current_assets", 0.0)),
        "current_liabilities": float(parsed.get("current_liabilities", 0.0)),
        "total_debt": float(parsed.get("total_debt", 0.0)),
        "total_equity": float(parsed.get("total_equity", 0.0)),
        "ocf": float(parsed.get("ocf", 0.0)),
        "fcf": float(parsed.get("fcf", 0.0)),
        "cf_period": "Google Search",
        "reported_per": float(parsed.get("reported_per", 0.0)),
        "reported_pbv": float(parsed.get("reported_pbv", 0.0)),
        "suggested_per": hist_per if hist_per > 0 else 15.0,
        "suggested_pbv": hist_pbv if hist_pbv > 0 else 1.5,
        "bandarmology_summary": parsed.get("bandarmology_summary") or "-",
        "period_note": parsed.get("period_note") or "Terbaru via Google Search",
        "source_summary": parsed.get("source_summary") or "Google Search Grounding (Gemini)",
    }


def compute_technical_and_flow(hist: pd.DataFrame) -> dict:
    if hist is None or hist.empty or len(hist) < 20:
        return {}

    df = hist.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    df["MA20"] = close.rolling(20).mean()
    df["MA50"] = close.rolling(50).mean()
    df["MA200"] = close.rolling(200).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    obv = (np.sign(close.diff()).fillna(0) * vol).cumsum()
    df["OBV"] = obv

    tp = (high + low + close) / 3.0
    raw_mf = tp * vol
    pos_mf = raw_mf.where(tp > tp.shift(1), 0.0).rolling(14).sum()
    neg_mf = raw_mf.where(tp < tp.shift(1), 0.0).rolling(14).sum()
    mfr = pos_mf / neg_mf.replace(0, np.nan)
    df["MFI14"] = 100 - (100 / (1 + mfr))

    hl_range = (high - low).replace(0, np.nan)
    mf_mult = ((close - low) - (high - close)) / hl_range
    mf_vol = mf_mult.fillna(0) * vol
    df["CMF20"] = mf_vol.rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)

    df["VWAP20"] = (tp * vol).rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)
    df["Vol_MA20"] = vol.rolling(20).mean()

    df["Txn_Value"] = close * vol
    avg_txn_20d = float(df["Txn_Value"].tail(20).mean())
    latest_vol = float(vol.iloc[-1])
    vol_ma20 = float(df["Vol_MA20"].iloc[-1]) if not pd.isna(df["Vol_MA20"].iloc[-1]) else 0.0
    vol_ratio = (latest_vol / vol_ma20) if vol_ma20 > 0 else 0.0

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()
    atr14 = float(df["ATR14"].iloc[-1]) if not pd.isna(df["ATR14"].iloc[-1]) else 0.0
    last_close = float(close.iloc[-1])
    atr_pct = (atr14 / last_close * 100) if last_close > 0 else 0.0

    daily_ret = close.pct_change().dropna()
    ann_volatility = float(daily_ret.std() * math.sqrt(252) * 100) if len(daily_ret) > 5 else 0.0
    rolling_max = close.cummax()
    drawdown = (close - rolling_max) / rolling_max
    max_drawdown = float(drawdown.min() * 100)

    cmf_val = float(df["CMF20"].iloc[-1]) if not pd.isna(df["CMF20"].iloc[-1]) else 0.0
    mfi_val = float(df["MFI14"].iloc[-1]) if not pd.isna(df["MFI14"].iloc[-1]) else 50.0
    vwap_val = float(df["VWAP20"].iloc[-1]) if not pd.isna(df["VWAP20"].iloc[-1]) else last_close
    obv_trend_up = df["OBV"].iloc[-1] > df["OBV"].iloc[-10] if len(df) >= 10 else True

    if cmf_val > 0.05 and obv_trend_up and last_close >= vwap_val:
        flow_phase = "AKUMULASI KUAT (Big Money Inflow)"
    elif cmf_val > 0 and obv_trend_up:
        flow_phase = "AKUMULASI MODERAT"
    elif cmf_val < -0.05 and not obv_trend_up and last_close < vwap_val:
        flow_phase = "DISTRIBUSI KUAT (Big Money Outflow)"
    elif cmf_val < 0:
        flow_phase = "DISTRIBUSI / TEKANAN JUAL"
    else:
        flow_phase = "NETRAL / KONSOLIDASI"

    if avg_txn_20d >= 50_000_000_000:
        liq_status = "SANGAT LIKUID (Big Cap / Institusi)"
    elif avg_txn_20d >= 5_000_000_000:
        liq_status = "LIKUID (Aman untuk Swing / Ritel)"
    elif avg_txn_20d >= 500_000_000:
        liq_status = "LIKUIDITAS MENENGAH (Waspada Slippage)"
    else:
        liq_status = "TIDAK LIKUID / SAHAM TIDUR (Risiko Tinggi)"

    return {
        "df": df,
        "last_close": last_close,
        "ma20": float(df["MA20"].iloc[-1]) if not pd.isna(df["MA20"].iloc[-1]) else 0.0,
        "ma50": float(df["MA50"].iloc[-1]) if not pd.isna(df["MA50"].iloc[-1]) else 0.0,
        "ma200": float(df["MA200"].iloc[-1]) if not pd.isna(df["MA200"].iloc[-1]) else 0.0,
        "rsi14": float(df["RSI14"].iloc[-1]) if not pd.isna(df["RSI14"].iloc[-1]) else 0.0,
        "macd": float(df["MACD"].iloc[-1]) if not pd.isna(df["MACD"].iloc[-1]) else 0.0,
        "macd_sig": float(df["MACD_Signal"].iloc[-1]) if not pd.isna(df["MACD_Signal"].iloc[-1]) else 0.0,
        "mfi14": mfi_val,
        "cmf20": cmf_val,
        "vwap20": vwap_val,
        "vol_ratio": vol_ratio,
        "flow_phase": flow_phase,
        "avg_txn_20d": avg_txn_20d,
        "liq_status": liq_status,
        "atr14": atr14,
        "atr_pct": atr_pct,
        "ann_volatility": ann_volatility,
        "max_drawdown": max_drawdown,
    }


def analyze_stock(d: dict, target_per: float, target_pbv: float, mos: float) -> dict:
    price, shares = d["price"], d["shares"]
    market_cap = (price * shares) if shares > 0 else d.get("market_cap", 0.0)
    d["market_cap"] = market_cap

    eps = (d["net_income"] / shares) if shares > 0 else 0.0
    bvps = (d["total_equity"] / shares) if shares > 0 else 0.0

    calc_per = (price / eps) if eps > 0 else 0.0
    calc_pbv = (price / bvps) if bvps > 0 else 0.0

    per = calc_per if calc_per > 0 else d.get("reported_per", 0.0)
    pbv = calc_pbv if calc_pbv > 0 else d.get("reported_pbv", 0.0)
    psr = (market_cap / d["revenue"]) if d["revenue"] > 0 else 0.0

    gpm = (d["gross_profit"] / d["revenue"]) if d["revenue"] > 0 else 0.0
    npm = (d["net_income"] / d["revenue"]) if d["revenue"] > 0 else 0.0
    roe = (d["net_income"] / d["total_equity"]) if d["total_equity"] > 0 else 0.0
    roa = (d["net_income"] / d["total_assets"]) if d["total_assets"] > 0 else 0.0
    der = (d["total_debt"] / d["total_equity"]) if d["total_equity"] > 0 else 0.0
    cr = (d["current_assets"] / d["current_liabilities"]) if d["current_liabilities"] > 0 else 0.0
    ocf_to_ni = (d["ocf"] / d["net_income"]) if d["net_income"] > 0 else 0.0
    fcf_yield = (d["fcf"] / market_cap) if market_cap > 0 else 0.0

    graham = math.sqrt(22.5 * eps * bvps) if (eps > 0 and bvps > 0) else 0.0
    rel_per = (eps * target_per) if eps > 0 else 0.0
    rel_pbv = (bvps * target_pbv) if bvps > 0 else 0.0

    valid_vals = [v for v in [graham, rel_per, rel_pbv] if v > 0]
    fair_value = (sum(valid_vals) / len(valid_vals)) if valid_vals else 0.0
    safe_price = fair_value * (1 - mos) if fair_value > 0 else 0.0
    upside = ((fair_value - price) / price) if (fair_value > 0 and price > 0) else 0.0

    return {
        "eps": eps, "bvps": bvps, "per": per, "pbv": pbv, "psr": psr,
        "gpm": gpm, "npm": npm, "roe": roe, "roa": roa, "der": der, "cr": cr,
        "ocf_to_ni": ocf_to_ni, "fcf_yield": fcf_yield,
        "graham": graham, "rel_per": rel_per, "rel_pbv": rel_pbv,
        "fair_value": fair_value, "safe_price": safe_price, "upside": upside,
    }


def build_excel_bytes(d: dict, r: dict, tech: dict, mos: float) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame([
            {"Pos": "Kode Saham", "Nilai": d["ticker"]},
            {"Pos": "Nama Perusahaan", "Nilai": d["name"]},
            {"Pos": "Periode Data", "Nilai": d["period_note"]},
            {"Pos": "Sumber Data", "Nilai": d["source_summary"]},
            {"Pos": "Harga Saham (IDR)", "Nilai": d["price"]},
            {"Pos": "Jumlah Saham Beredar", "Nilai": d["shares"]},
            {"Pos": "Kapitalisasi Pasar (IDR)", "Nilai": d["market_cap"]},
            {"Pos": "Pendapatan Usaha (IDR)", "Nilai": d["revenue"]},
            {"Pos": "Laba Bersih (IDR)", "Nilai": d["net_income"]},
            {"Pos": "Total Aset (IDR)", "Nilai": d["total_assets"]},
            {"Pos": "Total Utang (IDR)", "Nilai": d["total_debt"]},
            {"Pos": "Total Ekuitas (IDR)", "Nilai": d["total_equity"]},
            {"Pos": "Arus Kas Operasi (IDR)", "Nilai": d["ocf"]},
            {"Pos": "Free Cash Flow (IDR)", "Nilai": d["fcf"]},
        ]).to_excel(writer, sheet_name="1_Data_Keuangan", index=False)

        pd.DataFrame([
            {"Metrik": "EPS (IDR)", "Hasil": r["eps"]},
            {"Metrik": "PER Saat Ini (x)", "Hasil": r["per"]},
            {"Metrik": "BVPS (IDR)", "Hasil": r["bvps"]},
            {"Metrik": "PBV Saat Ini (x)", "Hasil": r["pbv"]},
            {"Metrik": "ROE (%)", "Hasil": r["roe"] * 100},
            {"Metrik": "DER (x)", "Hasil": r["der"]},
            {"Metrik": "OCF to Net Income (x)", "Hasil": r["ocf_to_ni"]},
            {"Metrik": "FCF Yield (%)", "Hasil": r["fcf_yield"] * 100},
            {"Metrik": "Graham Number (IDR)", "Hasil": r["graham"]},
            {"Metrik": "Rata-Rata Harga Wajar (IDR)", "Hasil": r["fair_value"]},
            {"Metrik": f"Harga Beli Aman MOS {int(mos*100)}% (IDR)", "Hasil": r["safe_price"]},
        ]).to_excel(writer, sheet_name="2_Valuasi_Fundamental", index=False)

        if tech:
            pd.DataFrame([
                {"Indikator": "Fase Aliran Dana (CMF/OBV)", "Nilai": tech["flow_phase"]},
                {"Indikator": "Money Flow Index (MFI 14)", "Nilai": round(tech["mfi14"], 2)},
                {"Indikator": "Chaikin Money Flow (CMF 20)", "Nilai": round(tech["cmf20"], 4)},
                {"Indikator": "VWAP 20 Hari (IDR)", "Nilai": round(tech["vwap20"], 2)},
                {"Indikator": "RSI 14", "Nilai": round(tech["rsi14"], 2)},
                {"Indikator": "Rata-Rata Nilai Transaksi 20H (IDR)", "Nilai": round(tech["avg_txn_20d"], 0)},
                {"Indikator": "Status Likuiditas", "Nilai": tech["liq_status"]},
                {"Indikator": "ATR 14 Hari (IDR)", "Nilai": round(tech["atr14"], 2)},
                {"Indikator": "Volatilitas Tahunan (%)", "Nilai": round(tech["ann_volatility"], 2)},
                {"Indikator": "Max Drawdown 1 Tahun (%)", "Nilai": round(tech["max_drawdown"], 2)},
            ]).to_excel(writer, sheet_name="3_Teknikal_Risiko", index=False)
    return output.getvalue()


# --- ANTARMUKA WEB ---
st.title("📈 Terminal Analisis Saham BEI (TTM Kuartalan, Aliran Dana & Manajemen Risiko)")
st.caption("Otomatis menghitung 4 kuartal terakhir (TTM), dilengkapi koreksi angka cepat, indikator aliran dana, volatilitas, dan position sizing.")

with st.sidebar:
    st.header("🔌 Sumber Data")
    data_source = st.radio(
        "Pilih Mesin Penarik Data:",
        ["Yahoo Finance Kuartalan TTM (Gratis)", "Google Search + AI (Butuh Tier 1)"],
    )

    gemini_key = ""
    if data_source == "Google Search + AI (Butuh Tier 1)":
        default_key = os.environ.get("GEMINI_API_KEY", "")
        gemini_key = st.text_input(
            "Masukkan Gemini API Key:",
            value=default_key,
            type="password",
        )

    st.divider()
    st.header("⚙️ Parameter Valuasi")
    use_auto_target = st.checkbox("Acuan PER & PBV Wajar Otomatis", value=True)
    manual_per = st.number_input("Target PER Wajar Manual (x)", 1.0, 100.0, 15.0, 0.5, disabled=use_auto_target)
    manual_pbv = st.number_input("Target PBV Wajar Manual (x)", 0.1, 20.0, 1.5, 0.1, disabled=use_auto_target)
    mos = st.slider("Margin of Safety (%)", 0, 70, 30, 5) / 100.0

    st.divider()
    st.header("🛡️ Profil Manajemen Risiko")
    portfolio_capital = st.number_input("Total Modal Portofolio (Rp):", min_value=1_000_000, value=100_000_000, step=5_000_000)
    risk_per_trade_pct = st.slider("Maksimal Risiko per Transaksi (%):", 0.5, 5.0, 1.0, 0.25)

col1, col2 = st.columns([4, 1])
with col1:
    ticker = st.text_input("Ketik Kode Saham BEI:", value="BBRI", placeholder="Misal: BBCA, BBRI, ADRO, GOTO, RUNS").strip().upper()
with col2:
    st.write("")
    st.write("")
    st.button("Analisis Lengkap", type="primary", use_container_width=True)

if ticker:
    try:
        with st.spinner(f"Memproses analisis menyeluruh untuk {ticker}..."):
            if data_source == "Google Search + AI (Butuh Tier 1)":
                data = fetch_via_google_search(ticker, gemini_key)
            else:
                data = fetch_via_yfinance_ttm(ticker)

            hist_df = fetch_price_history(ticker, period="1y")
            tech = compute_technical_and_flow(hist_df)

            if data["price"] == 0 and tech:
                data["price"] = tech["last_close"]

        with st.expander("✏️ Koreksi / Update Angka Keuangan Terbaru (Opsional - Jika Ada Rilis Kuartal Baru di Stockbit/RTI/IDX)"):
            st.caption("Ubah angka di bawah ini dalam satuan **Miliar Rupiah** (kecuali Harga dalam Rupiah penuh) untuk menghitung ulang seluruh rasio & harga wajar secara instan:")
            ec1, ec2, ec3, ec4 = st.columns(4)
            edit_price = ec1.number_input("Harga Saham (Rp)", value=float(data["price"]), step=5.0, key=f"p_{ticker}")
            edit_rev_b = ec2.number_input("Pendapatan TTM (Miliar Rp)", value=round(data["revenue"] / 1e9, 2), step=10.0, key=f"rev_{ticker}")
            edit_ni_b = ec3.number_input("Laba Bersih TTM (Miliar Rp)", value=round(data["net_income"] / 1e9, 2), step=10.0, key=f"ni_{ticker}")
            edit_eq_b = ec4.number_input("Total Ekuitas (Miliar Rp)", value=round(data["total_equity"] / 1e9, 2), step=10.0, key=f"eq_{ticker}")

            ec5, ec6, ec7, ec8 = st.columns(4)
            edit_assets_b = ec5.number_input("Total Aset (Miliar Rp)", value=round(data["total_assets"] / 1e9, 2), step=10.0, key=f"as_{ticker}")
            edit_debt_b = ec6.number_input("Total Utang (Miliar Rp)", value=round(data["total_debt"] / 1e9, 2), step=10.0, key=f"db_{ticker}")
            edit_ocf_b = ec7.number_input("Arus Kas Operasi (Miliar Rp)", value=round(data["ocf"] / 1e9, 2), step=10.0, key=f"ocf_{ticker}")
            edit_fcf_b = ec8.number_input("Free Cash Flow (Miliar Rp)", value=round(data["fcf"] / 1e9, 2), step=10.0, key=f"fcf_{ticker}")

            edit_shares_m = st.number_input("Jumlah Saham Beredar (Juta Lembar)", value=round(data["shares"] / 1e6, 2), step=10.0, key=f"sh_{ticker}")

            data["price"] = edit_price
            data["revenue"] = edit_rev_b * 1e9
            data["net_income"] = edit_ni_b * 1e9
            data["total_equity"] = edit_eq_b * 1e9
            data["total_assets"] = edit_assets_b * 1e9
            data["total_debt"] = edit_debt_b * 1e9
            data["ocf"] = edit_ocf_b * 1e9
            data["fcf"] = edit_fcf_b * 1e9
            data["shares"] = edit_shares_m * 1e6

        active_target_per = data["suggested_per"] if use_auto_target else manual_per
        active_target_pbv = data["suggested_pbv"] if use_auto_target else manual_pbv
        res = analyze_stock(data, active_target_per, active_target_pbv, mos)

        st.subheader(f"{data['name']} ({data['ticker']})")
        st.write(f"**Sektor:** {data['sector']} | **{data['period_note']}**")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Harga Saham Terkini", f"Rp {data['price']:,.0f}")
        m2.metric("PER (TTM)", f"{res['per']:.2f}x" if res["per"] > 0 else "Negatif", f"Acuan: {active_target_per:.1f}x")
        m3.metric("PBV Terkini", f"{res['pbv']:.2f}x" if res["pbv"] > 0 else "-", f"Acuan: {active_target_pbv:.2f}x")
        m4.metric("Rata-Rata Harga Wajar", f"Rp {res['fair_value']:,.0f}", f"{res['upside']*100:+.1f}% potensi")

        if tech:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Fase Aliran Dana", tech["flow_phase"].split("(")[0].strip(), f"CMF: {tech['cmf20']:+.2f} | MFI: {tech['mfi14']:.0f}")
            k2.metric("Likuiditas (Avg 20H)", f"Rp {tech['avg_txn_20d']/1e9:,.2f} M/hari", f"Vol Ratio: {tech['vol_ratio']:.2f}x")
            k3.metric("Volatilitas & ATR (14H)", f"Rp {tech['atr14']:,.0f} ({tech['atr_pct']:.1f}%)", f"Volatilitas Thn: {tech['ann_volatility']:.1f}%")
            k4.metric(f"Harga Aman (MOS {int(mos*100)}%)", f"Rp {res['safe_price']:,.0f}", f"Max DD 1Th: {tech['max_drawdown']:.1f}%")

        excel_file = build_excel_bytes(data, res, tech, mos)
        st.download_button(
            label="📥 Unduh Laporan Lengkap (Excel .xlsx)",
            data=excel_file,
            file_name=f"Analisis_Lengkap_{data['ticker']}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        st.divider()
        t1, t2, t3, t4, t5 = st.tabs([
            "💎 Valuasi Fundamental",
            "📊 Aliran Dana & Bandarmologi",
            "🌊 Likuiditas & Volatilitas",
            "🛡️ Position Sizing & Risk",
            "📑 Laporan Keuangan",
        ])

        with t1:
            st.dataframe(pd.DataFrame([
                {"Metode": "Graham Number", "Harga Wajar": f"Rp {res['graham']:,.0f}", "Batas Beli MOS": f"Rp {res['graham']*(1-mos):,.0f}"},
                {"Metode": f"Relative PER ({active_target_per:.1f}x)", "Harga Wajar": f"Rp {res['rel_per']:,.0f}", "Batas Beli MOS": f"Rp {res['rel_per']*(1-mos):,.0f}"},
                {"Metode": f"Relative PBV ({active_target_pbv:.2f}x)", "Harga Wajar": f"Rp {res['rel_pbv']:,.0f}", "Batas Beli MOS": f"Rp {res['rel_pbv']*(1-mos):,.0f}"},
            ]), use_container_width=True, hide_index=True)

            c_val1, c_val2 = st.columns(2)
            with c_val1:
                st.markdown("#### Filter Anti Value Trap")
                st.dataframe(pd.DataFrame([
                    {"Filter": "Laba Bersih > 0", "Aktual": f"Rp {data['net_income']:,.0f}", "Status": "LOLOS" if data["net_income"] > 0 else "WASPADA"},
                    {"Filter": "Arus Kas Operasi > 0", "Aktual": f"Rp {data['ocf']:,.0f}", "Status": "LOLOS" if data["ocf"] > 0 else "WASPADA"},
                    {"Filter": "DER <= 1.0x", "Aktual": f"{res['der']:.2f}x", "Status": "LOLOS" if res["der"] <= 1.0 else "WASPADA"},
                    {"Filter": "Current Ratio >= 1.0x", "Aktual": f"{res['cr']:.2f}x", "Status": "LOLOS" if res["cr"] >= 1.0 else "WASPADA"},
                ]), use_container_width=True, hide_index=True)
            with c_val2:
                st.markdown("#### Rasio Kinerja, Profitabilitas & Arus Kas")
                st.dataframe(pd.DataFrame([
                    {"Rasio": "EPS (TTM) / BVPS", "Nilai": f"Rp {res['eps']:,.2f} / Rp {res['bvps']:,.2f}"},
                    {"Rasio": "Gross / Net Margin", "Nilai": f"{res['gpm']*100:.2f}% / {res['npm']*100:.2f}%"},
                    {"Rasio": "ROE / ROA", "Nilai": f"{res['roe']*100:.2f}% / {res['roa']*100:.2f}%"},
                    {"Rasio": "OCF to Net Income / FCF Yield", "Nilai": f"{res['ocf_to_ni']:.2f}x / {res['fcf_yield']*100:.2f}%"},
                ]), use_container_width=True, hide_index=True)

        with t2:
            if tech:
                flow_info_text = (
                    f"**Deteksi Aliran Dana (Volume & Price Action):** {tech['flow_phase']}  \n"
                    f"**Catatan Pasar:** {data['bandarmology_summary']}"
                )
                st.info(flow_info_text)

                col_tf1, col_tf2 = st.columns(2)
                with col_tf1:
                    st.markdown("#### Indikator Aliran Dana & Akumulasi/Distribusi")
                    st.table(pd.DataFrame([
                        {"Indikator": "Chaikin Money Flow (CMF 20)", "Nilai": f"{tech['cmf20']:+.3f}", "Interpretasi": "Arus Masuk (>0)" if tech["cmf20"] > 0 else "Arus Keluar (<0)"},
                        {"Indikator": "Money Flow Index (MFI 14)", "Nilai": f"{tech['mfi14']:.1f}", "Interpretasi": "Overbought (>80)" if tech["mfi14"] > 80 else ("Oversold (<20)" if tech["mfi14"] < 20 else "Netral (20-80)")},
                        {"Indikator": "VWAP 20 Hari (Modal Rata-rata)", "Nilai": f"Rp {tech['vwap20']:,.0f}", "Interpretasi": "Harga di Atas VWAP (Bullish)" if tech["last_close"] >= tech["vwap20"] else "Harga di Bawah VWAP (Bearish)"},
                        {"Indikator": "Lonjakan Volume Hari Ini", "Nilai": f"{tech['vol_ratio']:.2f}x rata-rata", "Interpretasi": "Spike Volume Tinggi (>1.5x)" if tech["vol_ratio"] > 1.5 else "Volume Normal"},
                    ]))
                with col_tf2:
                    st.markdown("#### Indikator Tren & Momentum Teknikal")
                    st.table(pd.DataFrame([
                        {"Indikator": "Moving Average 20 (MA20)", "Nilai": f"Rp {tech['ma20']:,.0f}", "Status": "Uptrend Jangka Pendek" if tech["last_close"] > tech["ma20"] else "Downtrend Jangka Pendek"},
                        {"Indikator": "Moving Average 50 (MA50)", "Nilai": f"Rp {tech['ma50']:,.0f}", "Status": "Uptrend Menengah" if tech["last_close"] > tech["ma50"] else "Downtrend Menengah"},
                        {"Indikator": "Moving Average 200 (MA200)", "Nilai": f"Rp {tech['ma200']:,.0f}", "Status": "Bullish Jangka Panjang" if tech["last_close"] > tech["ma200"] else "Bearish Jangka Panjang"},
                        {"Indikator": "RSI (14) & MACD", "Nilai": f"RSI: {tech['rsi14']:.1f} | MACD: {tech['macd']:.1f}", "Status": "Momentum Positif" if tech["macd"] > tech["macd_sig"] else "Momentum Melemah"},
                    ]))

                st.markdown("#### Grafik Harga & Moving Average (1 Tahun Terakhir)")
                chart_df = tech["df"][["Close", "MA20", "MA50", "VWAP20"]].dropna()
                st.line_chart(chart_df)

                st.markdown("#### Grafik On-Balance Volume (OBV - Jejak Akumulasi/Distribusi)")
                st.area_chart(tech["df"][["OBV"]].tail(120))
            else:
                st.warning("Data historis harga tidak mencukupi untuk menghitung indikator teknikal.")

        with t3:
            if tech:
                st.markdown(f"### Status Likuiditas: **{tech['liq_status']}**")
                l1, l2, l3 = st.columns(3)
                l1.metric("Rata-rata Transaksi Harian (20H)", f"Rp {tech['avg_txn_20d']:,.0f}")
                l2.metric("Average True Range (ATR 14H)", f"Rp {tech['atr14']:,.0f} ({tech['atr_pct']:.2f}% / hari)")
                l3.metric("Volatilitas Tahunan & Max Drawdown", f"{tech['ann_volatility']:.1f}% / thn", f"Max Drawdown: {tech['max_drawdown']:.1f}%", delta_color="inverse")

                st.markdown("#### Panduan Praktis Likuiditas & Volatilitas")
                guidance_text = (
                    f"- **Batas Aman Posisi Terhadap Likuiditas:** Untuk menghindari kesulitan jual (*slippage*), idealnya nilai pembelian Anda tidak melebihi **1% - 2% dari rata-rata transaksi harian**, yaitu maksimal sekitar **Rp {tech['avg_txn_20d']*0.015:,.0f}** per transaksi.\n"
                    f"- **Fluktuasi Harian Normal:** Dengan ATR 14 hari sebesar **Rp {tech['atr14']:,.0f}** ({tech['atr_pct']:.2f}%), pergerakan naik-turun harian di kisaran tersebut tergolong fluktuasi normal."
                )
                st.write(guidance_text)

                st.markdown("#### Nilai Transaksi Harian (IDR) - 60 Hari Terakhir")
                st.bar_chart(tech["df"]["Txn_Value"].tail(60))
            else:
                st.warning("Data historis tidak tersedia untuk menghitung likuiditas dan volatilitas.")

        with t4:
            st.markdown("### 🛡️ Kalkulator Position Sizing & Stop Loss Otomatis (Satuan Lot BEI)")
            st.caption("1 Lot BEI = 100 lembar saham. Perhitungan menyesuaikan batas risiko portofolio Anda di menu samping.")

            entry_price = st.number_input("Rencana Harga Beli / Entry (Rp):", min_value=1.0, value=float(max(data["price"], 1.0)), step=5.0)
            atr_ref = tech["atr14"] if (tech and tech["atr14"] > 0) else (entry_price * 0.03)
            default_sl = max(1.0, round(entry_price - (1.5 * atr_ref)))

            col_ps1, col_ps2 = st.columns(2)
            with col_ps1:
                sl_mode = st.radio("Metode Penentuan Stop Loss:", ["Otomatis Berbasis Volatilitas (1.5x ATR)", "Input Manual Harga Stop Loss"])
            with col_ps2:
                if sl_mode == "Otomatis Berbasis Volatilitas (1.5x ATR)":
                    stop_loss_price = default_sl
                    st.info(f"Stop Loss Otomatis (Entry - 1.5x ATR): **Rp {stop_loss_price:,.0f}**")
                else:
                    stop_loss_price = st.number_input("Harga Stop Loss Manual (Rp):", min_value=1.0, max_value=float(entry_price), value=float(default_sl), step=5.0)

            risk_per_share = entry_price - stop_loss_price
            max_risk_rp = portfolio_capital * (risk_per_trade_pct / 100.0)

            if risk_per_share > 0:
                max_shares = int(max_risk_rp // risk_per_share)
                rec_lots = max_shares // 100
                rec_shares = rec_lots * 100
                position_value = rec_shares * entry_price
                portfolio_alloc_pct = (position_value / portfolio_capital) * 100
                actual_risk_rp = rec_shares * risk_per_share
                sl_distance_pct = (risk_per_share / entry_price) * 100

                tp1_price = entry_price + (2 * risk_per_share)
                tp2_price = entry_price + (3 * risk_per_share)

                ps1, ps2, ps3, ps4 = st.columns(4)
                ps1.metric("Ukuran Posisi Ideal", f"{rec_lots:,} Lot", f"{rec_shares:,} lembar saham")
                ps2.metric("Total Modal Pembelian", f"Rp {position_value:,.0f}", f"{portfolio_alloc_pct:.1f}% dari portofolio")
                ps3.metric("Risiko Jika Kena Stop Loss", f"Rp {actual_risk_rp:,.0f}", f"Jarak SL: -{sl_distance_pct:.2f}%", delta_color="inverse")
                ps4.metric("Target Profit (R:R 1:2 / 1:3)", f"Rp {tp1_price:,.0f} / Rp {tp2_price:,.0f}", f"Potensi +{(tp1_price-entry_price)/entry_price*100:.1f}%")

                if portfolio_alloc_pct > 25:
                    st.warning(f"⚠️ **Peringatan Konsentrasi:** Alokasi posisi ini memakan **{portfolio_alloc_pct:.1f}%** dari total modal Anda karena jarak Stop Loss terlalu rapat. Pertimbangkan memperlebar jarak Stop Loss atau membatasi alokasi maksimal 15%-20% per emiten.")
            else:
                st.error("Harga Stop Loss harus lebih rendah daripada Harga Beli (Entry) untuk menghitung ukuran posisi.")

        with t5:
            fin_rows = [
                {"Pos Keuangan": "Pendapatan Usaha (TTM)", "Nilai (IDR)": f"Rp {data['revenue']:,.0f}"},
                {"Pos Keuangan": "Laba Kotor (TTM)", "Nilai (IDR)": f"Rp {data['gross_profit']:,.0f}"},
                {"Pos Keuangan": "Laba Usaha (TTM)", "Nilai (IDR)": f"Rp {data['operating_income']:,.0f}"},
                {"Pos Keuangan": "Laba Bersih (TTM)", "Nilai (IDR)": f"Rp {data['net_income']:,.0f}"},
                {"Pos Keuangan": "Total Aset", "Nilai (IDR)": f"Rp {data['total_assets']:,.0f}"},
                {"Pos Keuangan": "Total Utang", "Nilai (IDR)": f"Rp {data['total_debt']:,.0f}"},
                {"Pos Keuangan": "Total Ekuitas", "Nilai (IDR)": f"Rp {data['total_equity']:,.0f}"},
                {"Pos Keuangan": f"Arus Kas Operasi ({data.get('cf_period', '-')})", "Nilai (IDR)": f"Rp {data['ocf']:,.0f}"},
                {"Pos Keuangan": f"Free Cash Flow ({data.get('cf_period', '-')})", "Nilai (IDR)": f"Rp {data['fcf']:,.0f}"},
            ]
            st.dataframe(pd.DataFrame(fin_rows), use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Terjadi kendala: {e}")
