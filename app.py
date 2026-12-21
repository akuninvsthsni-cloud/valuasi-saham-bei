import io
import math
import os
import json
import pandas as pd
import streamlit as st
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

st.set_page_config(page_title="Screener & Valuasi Saham BEI + AI Search", page_icon="📈", layout="wide")


class FinancialMetricsSchema(BaseModel):
    company_name: str = Field(description="Nama lengkap perusahaan tercatat di BEI")
    sector: str = Field(description="Sektor industri perusahaan")
    price: float = Field(description="Harga saham terbaru dalam IDR (angka saja)")
    shares: float = Field(description="Total jumlah saham beredar dalam lembar (angka penuh, bukan jutaan)")
    revenue: float = Field(description="Pendapatan usaha / revenue terbaru (tahunan atau disetahunkan) dalam IDR penuh")
    gross_profit: float = Field(description="Laba kotor terbaru dalam IDR penuh")
    operating_income: float = Field(description="Laba usaha / EBIT terbaru dalam IDR penuh")
    net_income: float = Field(description="Laba bersih yang dapat diatribusikan ke pemilik entitas induk dalam IDR penuh")
    total_assets: float = Field(description="Total aset terbaru dalam IDR penuh")
    current_assets: float = Field(description="Total aset lancar terbaru dalam IDR penuh (0 jika perbankan)")
    current_liabilities: float = Field(description="Total liabilitas jangka pendek terbaru dalam IDR penuh (0 jika perbankan)")
    total_debt: float = Field(description="Total liabilitas atau total utang berbunga terbaru dalam IDR penuh")
    total_equity: float = Field(description="Total ekuitas terbaru dalam IDR penuh")
    ocf: float = Field(description="Arus kas bersih dari aktivitas operasi (Operating Cash Flow) dalam IDR penuh")
    fcf: float = Field(description="Free Cash Flow dalam IDR penuh (0 jika tidak tersedia)")
    period_note: str = Field(description="Periode laporan keuangan yang ditemukan, misal: FY 2025 atau Q3 2026")
    source_summary: str = Field(description="Ringkasan singkat sumber data yang ditemukan dari Google Search")


def get_latest_val(df: pd.DataFrame, keys: list[str]) -> float:
    if df is None or df.empty:
        return 0.0
    for key in keys:
        if key in df.index:
            series = df.loc[key].dropna()
            if not series.empty:
                return float(series.iloc[0])
    return 0.0


@st.cache_data(ttl=900)
def fetch_via_yfinance(ticker_raw: str) -> dict:
    clean = ticker_raw.strip().upper()
    yf_ticker = f"{clean}.JK" if (not clean.endswith(".JK") and len(clean) == 4) else clean

    stock = yf.Ticker(yf_ticker)
    info = stock.info or {}

    price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose") or 0.0
    shares = info.get("sharesOutstanding") or 0.0
    market_cap = info.get("marketCap") or (price * shares)

    if price == 0 and not info.get("shortName"):
        raise ValueError(f"Kode saham '{yf_ticker}' tidak ditemukan di server Yahoo Finance.")

    inc = stock.income_stmt
    bal = stock.balance_sheet
    cf = stock.cashflow

    return {
        "ticker": yf_ticker,
        "name": info.get("longName") or info.get("shortName") or yf_ticker,
        "sector": info.get("sector") or "-",
        "industry": info.get("industry") or "-",
        "price": float(price),
        "shares": float(shares),
        "market_cap": float(market_cap),
        "revenue": get_latest_val(inc, ["Total Revenue", "Operating Revenue"]),
        "gross_profit": get_latest_val(inc, ["Gross Profit"]),
        "operating_income": get_latest_val(inc, ["Operating Income", "EBIT"]),
        "net_income": get_latest_val(inc, ["Net Income", "Net Income Common Stockholders"]),
        "total_assets": get_latest_val(bal, ["Total Assets"]),
        "current_assets": get_latest_val(bal, ["Current Assets"]),
        "current_liabilities": get_latest_val(bal, ["Current Liabilities"]),
        "total_debt": get_latest_val(bal, ["Total Debt", "Total Liabilities Net Minority Interest"]),
        "total_equity": get_latest_val(bal, ["Stockholders Equity", "Total Equity Gross Minority Interest"]),
        "ocf": get_latest_val(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"]),
        "fcf": get_latest_val(cf, ["Free Cash Flow"]),
        "period_note": "Laporan Tahunan Terbaru (Yahoo Finance)",
        "source_summary": "Yahoo Finance (yfinance)",
    }


@st.cache_data(ttl=900)
def fetch_via_google_search(ticker_raw: str, api_key: str) -> dict:
    if not api_key:
        raise ValueError("Masukkan Gemini API Key di menu samping (Sidebar) untuk menggunakan mode Google Search.")

    clean_code = ticker_raw.strip().upper().replace(".JK", "")
    client = genai.Client(api_key=api_key)

    prompt = f"""
    Cari data harga saham terbaru dan laporan keuangan terkini untuk emiten Bursa Efek Indonesia (BEI) dengan kode saham: {clean_code}.
    Gunakan Google Search untuk mencari data dari sumber terpercaya seperti idx.co.id, IDN Financials, Stockbit, Yahoo Finance, atau berita keuangan terbaru.
    Pastikan semua angka keuangan (revenue, net_income, total_assets, total_equity, dll.) dikonversi ke dalam satuan RUPIAH PENUH (bukan dalam jutaan atau miliaran).
    Jika suatu angka tidak ditemukan, isi dengan 0.
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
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
        "period_note": parsed.get("period_note") or "Terbaru via Google Search",
        "source_summary": parsed.get("source_summary") or "Google Search Grounding (Gemini)",
    }


def analyze_stock(d: dict, target_per: float, target_pbv: float, mos: float) -> dict:
    price, shares = d["price"], d["shares"]
    eps = (d["net_income"] / shares) if shares > 0 else 0.0
    bvps = (d["total_equity"] / shares) if shares > 0 else 0.0

    per = (price / eps) if eps > 0 else 0.0
    pbv = (price / bvps) if bvps > 0 else 0.0
    psr = (d["market_cap"] / d["revenue"]) if d["revenue"] > 0 else 0.0

    gpm = (d["gross_profit"] / d["revenue"]) if d["revenue"] > 0 else 0.0
    npm = (d["net_income"] / d["revenue"]) if d["revenue"] > 0 else 0.0
    roe = (d["net_income"] / d["total_equity"]) if d["total_equity"] > 0 else 0.0
    roa = (d["net_income"] / d["total_assets"]) if d["total_assets"] > 0 else 0.0
    der = (d["total_debt"] / d["total_equity"]) if d["total_equity"] > 0 else 0.0
    cr = (d["current_assets"] / d["current_liabilities"]) if d["current_liabilities"] > 0 else 0.0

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
        "graham": graham, "rel_per": rel_per, "rel_pbv": rel_pbv,
        "fair_value": fair_value, "safe_price": safe_price, "upside": upside,
    }


def build_excel_bytes(d: dict, r: dict, mos: float) -> bytes:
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
        ]).to_excel(writer, sheet_name="1_Data_Keuangan", index=False)

        pd.DataFrame([
            {"Metrik": "EPS (IDR)", "Hasil": r["eps"]},
            {"Metrik": "PER (x)", "Hasil": r["per"]},
            {"Metrik": "BVPS (IDR)", "Hasil": r["bvps"]},
            {"Metrik": "PBV (x)", "Hasil": r["pbv"]},
            {"Metrik": "ROE (%)", "Hasil": r["roe"] * 100},
            {"Metrik": "DER (x)", "Hasil": r["der"]},
            {"Metrik": "Graham Number (IDR)", "Hasil": r["graham"]},
            {"Metrik": "Rata-Rata Harga Wajar (IDR)", "Hasil": r["fair_value"]},
            {"Metrik": f"Harga Beli Aman MOS {int(mos*100)}% (IDR)", "Hasil": r["safe_price"]},
        ]).to_excel(writer, sheet_name="2_Valuasi_Rasio", index=False)
    return output.getvalue()


# --- ANTARMUKA WEB ---
st.title("📈 Web Screener & Valuasi Saham BEI")
st.caption("Tarik data laporan keuangan otomatis via Yahoo Finance atau langsung dari Google Search (IDX, IDN Financials, Berita Keuangan).")

with st.sidebar:
    st.header("🔌 Sumber Data")
    data_source = st.radio(
        "Pilih Mesin Penarik Data:",
        ["Yahoo Finance (Gratis Tanpa Key)", "Google Search + AI (Gemini Grounding)"],
    )

    gemini_key = ""
    if data_source == "Google Search + AI (Gemini Grounding)":
        default_key = os.environ.get("GEMINI_API_KEY", "")
        gemini_key = st.text_input(
            "Masukkan Gemini API Key:",
            value=default_key,
            type="password",
            help="Dapatkan API Key gratis di aistudio.google.com",
        )
        st.caption("Mode ini mencari data terbaru di Google (termasuk idx.co.id & rilis kuartalan) lalu menyusunnya otomatis.")

    st.divider()
    st.header("⚙️ Parameter Valuasi")
    target_per = st.number_input("Target PER Wajar (x)", 1.0, 100.0, 15.0, 0.5)
    target_pbv = st.number_input("Target PBV Wajar (x)", 0.1, 20.0, 1.5, 0.1)
    mos = st.slider("Margin of Safety (%)", 0, 70, 30, 5) / 100.0

col1, col2 = st.columns([4, 1])
with col1:
    ticker = st.text_input("Ketik Kode Saham BEI:", value="BBRI", placeholder="Misal: BBCA, RUNS, PPRO, ADRO, GOTO").strip().upper()
with col2:
    st.write("")
    st.write("")
    st.button("Cari & Analisis", type="primary", use_container_width=True)

if ticker:
    try:
        with st.spinner(f"Mengambil data terbaru untuk {ticker} melalui {data_source}..."):
            if data_source == "Google Search + AI (Gemini Grounding)":
                data = fetch_via_google_search(ticker, gemini_key)
            else:
                data = fetch_via_yfinance(ticker)
            res = analyze_stock(data, target_per, target_pbv, mos)

        st.subheader(f"{data['name']} ({data['ticker']})")
        st.write(f"**Sektor:** {data['sector']} | **Periode:** {data['period_note']} | **Sumber:** {data['source_summary']}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Harga Terkini", f"Rp {data['price']:,.0f}")
        c2.metric("Rata-Rata Harga Wajar", f"Rp {res['fair_value']:,.0f}", f"{res['upside']*100:+.1f}%")
        c3.metric(f"Harga Aman (MOS {int(mos*100)}%)", f"Rp {res['safe_price']:,.0f}")
        c4.metric("Market Cap", f"Rp {data['market_cap']/1e12:,.2f} T")

        excel_file = build_excel_bytes(data, res, mos)
        st.download_button(
            label="📥 Unduh Hasil Analisis (Excel .xlsx)",
            data=excel_file,
            file_name=f"Valuasi_{data['ticker']}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        st.divider()
        t1, t2, t3 = st.tabs(["💎 Valuasi & Value Trap", "📊 Rasio Fundamental", "📑 Laporan Keuangan"])

        with t1:
            st.dataframe(pd.DataFrame([
                {"Metode": "Graham Number", "Harga Wajar": f"Rp {res['graham']:,.0f}", "Batas Beli MOS": f"Rp {res['graham']*(1-mos):,.0f}"},
                {"Metode": f"Relative PER ({target_per}x)", "Harga Wajar": f"Rp {res['rel_per']:,.0f}", "Batas Beli MOS": f"Rp {res['rel_per']*(1-mos):,.0f}"},
                {"Metode": f"Relative PBV ({target_pbv}x)", "Harga Wajar": f"Rp {res['rel_pbv']:,.0f}", "Batas Beli MOS": f"Rp {res['rel_pbv']*(1-mos):,.0f}"},
            ]), use_container_width=True, hide_index=True)

            st.markdown("#### Filter Kesehatan Bisnis (Anti Value Trap)")
            st.dataframe(pd.DataFrame([
                {"Filter": "Laba Bersih > 0", "Aktual": f"Rp {data['net_income']:,.0f}", "Status": "LOLOS" if data["net_income"] > 0 else "WASPADA"},
                {"Filter": "Arus Kas Operasi > 0", "Aktual": f"Rp {data['ocf']:,.0f}", "Status": "LOLOS" if data["ocf"] > 0 else "WASPADA"},
                {"Filter": "DER <= 1.0x", "Aktual": f"{res['der']:.2f}x", "Status": "LOLOS" if res["der"] <= 1.0 else "WASPADA"},
                {"Filter": "Current Ratio >= 1.0x", "Aktual": f"{res['cr']:.2f}x", "Status": "LOLOS" if res["cr"] >= 1.0 else "WASPADA"},
            ]), use_container_width=True, hide_index=True)

        with t2:
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.table(pd.DataFrame({
                    "Rasio Valuasi": ["EPS", "PER", "BVPS", "PBV", "PSR"],
                    "Nilai": [f"Rp {res['eps']:,.2f}", f"{res['per']:.2f}x", f"Rp {res['bvps']:,.2f}", f"{res['pbv']:.2f}x", f"{res['psr']:.2f}x"]
                }))
            with r_col2:
                st.table(pd.DataFrame({
                    "Rasio Kinerja": ["Gross Margin", "Net Margin", "ROE", "ROA", "DER", "Current Ratio"],
                    "Nilai": [f"{res['gpm']*100:.2f}%", f"{res['npm']*100:.2f}%", f"{res['roe']*100:.2f}%", f"{res['roa']*100:.2f}%", f"{res['der']:.2f}x", f"{res['cr']:.2f}x"]
                }))

        with t3:
            fin_rows = [
                {"Pos Keuangan": "Pendapatan Usaha", "Nilai (IDR)": f"Rp {data['revenue']:,.0f}"},
                {"Pos Keuangan": "Laba Kotor", "Nilai (IDR)": f"Rp {data['gross_profit']:,.0f}"},
                {"Pos Keuangan": "Laba Usaha", "Nilai (IDR)": f"Rp {data['operating_income']:,.0f}"},
                {"Pos Keuangan": "Laba Bersih", "Nilai (IDR)": f"Rp {data['net_income']:,.0f}"},
                {"Pos Keuangan": "Total Aset", "Nilai (IDR)": f"Rp {data['total_assets']:,.0f}"},
                {"Pos Keuangan": "Total Utang", "Nilai (IDR)": f"Rp {data['total_debt']:,.0f}"},
                {"Pos Keuangan": "Total Ekuitas", "Nilai (IDR)": f"Rp {data['total_equity']:,.0f}"},
                {"Pos Keuangan": "Arus Kas Operasi", "Nilai (IDR)": f"Rp {data['ocf']:,.0f}"},
                {"Pos Keuangan": "Free Cash Flow", "Nilai (IDR)": f"Rp {data['fcf']:,.0f}"},
            ]
            st.dataframe(pd.DataFrame(fin_rows), use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Terjadi kendala: {e}")
