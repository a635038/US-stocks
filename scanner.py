import io
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
import pandas as pd
import requests
import yfinance as yf

SECTOR_MAP = {
    "Technology": "資訊科技",
    "Information Technology": "資訊科技",
    "Semiconductors": "半導體",
    "Healthcare": "醫療保健",
    "Health Care": "醫療保健",
    "Financials": "金融服務",
    "Financial Services": "金融服務",
    "Consumer Cyclical": "非必需消費品",
    "Consumer Discretionary": "非必需消費品",
    "Communication Services": "通訊服務",
    "Industrials": "工業",
    "Consumer Defensive": "必需消費品",
    "Consumer Staples": "必需消費品",
    "Energy": "能源",
    "Basic Materials": "原物料",
    "Materials": "原物料",
    "Real Estate": "房地產",
    "Utilities": "公用事業",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; StockScanner/1.0)"}


def clean_symbol(sym):
    return str(sym).strip().upper().replace(".", "-")


def fetch_sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    df = tables[0]
    col = "Symbol" if "Symbol" in df.columns else df.columns[0]
    return [clean_symbol(x) for x in df[col].dropna().tolist()]


def fetch_nasdaq100_tickers():
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    for t in tables:
        cols = [str(c) for c in t.columns]
        for candidate in ["Ticker", "Symbol"]:
            if candidate in cols:
                return [clean_symbol(x) for x in t[candidate].dropna().tolist()]
    return []


def fetch_dow30_tickers():
    url = "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    for t in tables:
        cols = [str(c) for c in t.columns]
        for candidate in ["Symbol", "Ticker"]:
            if candidate in cols:
                return [clean_symbol(x) for x in t[candidate].dropna().tolist()]
    return []


def fetch_sox_tickers():
    url = "https://en.wikipedia.org/wiki/PHLX_Semiconductor_Index"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    for t in tables:
        cols = [str(c) for c in t.columns]
        for candidate in ["Ticker", "Symbol"]:
            if candidate in cols:
                return [clean_symbol(x) for x in t[candidate].dropna().tolist()]
    return []


def load_backup_tickers(filepath="tickers.txt"):
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        return [clean_symbol(line) for line in f if line.strip() and not line.startswith("#")]


def dedup_tickers(ticker_list):
    deduped = []
    seen = set()
    for t in ticker_list:
        if t and len(t) <= 6 and t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


def extract_ticker_df(data, ticker, total_tickers):
    if data is None or data.empty:
        return None
    if total_tickers == 1 and not isinstance(data.columns, pd.MultiIndex):
        return data
    if isinstance(data.columns, pd.MultiIndex):
        lvl0 = set(data.columns.get_level_values(0))
        lvl1 = set(data.columns.get_level_values(1))
        if ticker in lvl0:
            return data[ticker]
        if ticker in lvl1:
            return data.xs(ticker, axis=1, level=1)
        return None
    return data[ticker] if ticker in data.columns else None


def filter_sp500_top150(sp500_tickers, data, total_tickers):
    metrics = []
    for ticker in sp500_tickers:
        try:
            df = extract_ticker_df(data, ticker, total_tickers)
            if df is None or df.empty:
                continue
            sub = df.dropna(subset=["Close", "Volume"]).tail(5)
            if len(sub) < 5:
                continue
            vol_5d = float(sub["Volume"].sum())
            turnover_5d = float((sub["Close"] * sub["Volume"]).sum())
            metrics.append({
                "ticker": ticker,
                "vol_5d": vol_5d,
                "turnover_5d": turnover_5d,
            })
        except Exception:
            continue

    if not metrics:
        return sp500_tickers

    mdf = pd.DataFrame(metrics)
    top_vol = set(mdf.sort_values("vol_5d", ascending=False).head(150)["ticker"].tolist())
    top_turnover = set(mdf.sort_values("turnover_5d", ascending=False).head(150)["ticker"].tolist())
    qualified = [m["ticker"] for m in metrics if m["ticker"] in top_vol and m["ticker"] in top_turnover]
    print(f"[S&P 500 流動性篩選] 近5日量前150 ∩ 金額前150 -> {len(qualified)} 檔")
    return qualified


def get_chinese_sector(ticker_symbol):
    try:
        info = yf.Ticker(ticker_symbol).info or {}
        sector_en = info.get("sector") or info.get("industry") or ""
        if not sector_en:
            return "未分類"
        return SECTOR_MAP.get(sector_en, sector_en)
    except Exception:
        return "未分類"


def analyze_stock(ticker, df):
    if df is None or df.empty:
        return None
    df = df.dropna(subset=["Close", "Volume"]).copy()
    if len(df) < 20:
        return None

    # 1. 以收盤價計算 5 EMA、10 MA 與 10 日平均成交量
    df["EMA5"] = df["Close"].ewm(span=5, adjust=False).mean()
    df["MA10"] = df["Close"].rolling(window=10).mean()
    df["VOL_MA10"] = df["Volume"].rolling(window=10).mean()
    df["DIFF"] = df["EMA5"] - df["MA10"]

    # 2. 檢查近 5 個交易日（含當日）內是否發生黃金交叉或死亡交叉（需 6 筆資料形成 5 個日變動）
    recent_6 = df.tail(6).reset_index()
    if len(recent_6) < 6:
        return None

    date_col = recent_6.columns[0]
    last_pos_in_recent6 = len(recent_6) - 1

    cross_label = None
    cross_date_str = ""
    days_ago = None

    # 從最近一天往回找近 5 個交易日內最近一次交叉
    for idx in range(last_pos_in_recent6, 0, -1):
        prev_d = recent_6.loc[idx - 1, "DIFF"]
        curr_d = recent_6.loc[idx, "DIFF"]
        if pd.isna(prev_d) or pd.isna(curr_d):
            continue

        if prev_d <= 0 and curr_d > 0:
            cross_label = "黃金"
            cross_date_str = pd.to_datetime(recent_6.loc[idx, date_col]).strftime("%m/%d")
            days_ago = last_pos_in_recent6 - idx
            break
        elif prev_d >= 0 and curr_d < 0:
            cross_label = "死亡"
            cross_date_str = pd.to_datetime(recent_6.loc[idx, date_col]).strftime("%m/%d")
            days_ago = last_pos_in_recent6 - idx
            break

    if not cross_label:
        return None

    # 3. 近 5 個交易日（含當日）內，至少有 1 天的成交量 > 近 10 日平均成交量 * 1.5
    recent_5 = df.tail(5)
    vol_cond = (recent_5["Volume"] > (recent_5["VOL_MA10"] * 1.5)).any()
    if not vol_cond:
        return None

    # 4. 計算近 5 個交易日最高成交量與 10 日平均成交量的倍數 (X.XX)
    max_vol_row = recent_5.loc[recent_5["Volume"].idxmax()]
    max_vol = float(max_vol_row["Volume"])
    vol_ma10_at_max = float(max_vol_row["VOL_MA10"]) if pd.notna(max_vol_row["VOL_MA10"]) else 0.0
    last_row = df.iloc[-1]
    fallback_ma10 = float(last_row["VOL_MA10"]) if pd.notna(last_row["VOL_MA10"]) else 0.0
    denom_ma10 = vol_ma10_at_max if vol_ma10_at_max > 0 else fallback_ma10

    vol_ratio = (max_vol / denom_ma10) if denom_ma10 > 0 else 0.0
    note = f"{cross_date_str} {days_ago}日前{cross_label}交叉/成交量{vol_ratio:.2f}"

    return {
        "ticker": ticker.replace("-", "."),
        "raw_ticker": ticker,
        "close": round(float(last_row["Close"]), 2),
        "cross_type": cross_label,
        "note": note,
    }


def make_recipient_alias(email_addr):
    # 使用 Gmail +別名避免 From 與 To 完全一致導致介面顯示為 "me"
    if "@" in email_addr:
        local, domain = email_addr.split("@", 1)
        if "+" not in local:
            return f"{local}+scanner@{domain}"
    return email_addr


def send_email(results, total_scanned):
    gmail_user = os.environ.get("GMAIL_USER")
    gmail_pass = os.environ.get("GMAIL_APP_PASSWORD")
    if not gmail_user or not gmail_pass:
        raise ValueError("缺少 GMAIL_USER 或 GMAIL_APP_PASSWORD 環境變數")

    recipient_addr = make_recipient_alias(gmail_user)
    today_str = datetime.utcnow().strftime("%Y-%m-%d")
    subject = f"美股四大指數盤後篩選 ({today_str}) - {len(results)} 檔符合"

    if results:
        rows_html = ""
        current_sector = None
        for r in results:
            if r["sector"] != current_sector:
                current_sector = r["sector"]
                rows_html += f"""
                <tr style="background-color:#e9eff7;">
                  <td colspan="4" style="padding:8px;border:1px solid #ddd;font-weight:bold;color:#1f3a5f;">
                    【{current_sector}】
                  </td>
                </tr>
                """
            cross_color = "#c62828" if r["cross_type"] == "黃金" else "#1b5e20"
            rows_html += f"""
            <tr>
              <td style="padding:8px;border:1px solid #ddd;"><b>{r['ticker']}</b></td>
              <td style="padding:8px;border:1px solid #ddd;">${r['close']:,.2f}</td>
              <td style="padding:8px;border:1px solid #ddd;">{r['sector']}</td>
              <td style="padding:8px;border:1px solid #ddd;"><span style="color:{cross_color};font-weight:bold;">{r['note']}</span></td>
            </tr>
            """
        body_html = f"""
        <h3>美股四大指數收盤後技術篩選清單</h3>
        <p>
          <b>掃描範圍：</b>四大指數去重複（標普 500 限近 5 日成交量與成交金額均前 150）共 {total_scanned} 檔<br>
          <b>篩選條件：</b>收盤價計算 5 EMA / 10 MA 近 5 日內有黃金或死亡交叉，且近 5 日內至少 1 天成交量 &gt; 10 日均量 × 1.5（相同產業集中排列）
        </p>
        <table style="border-collapse:collapse;font-family:Arial,sans-serif;font-size:13px;">
          <thead>
            <tr style="background-color:#f2f2f2;">
              <th style="padding:8px;border:1px solid #ddd;">美股代號</th>
              <th style="padding:8px;border:1px solid #ddd;">當日收盤價</th>
              <th style="padding:8px;border:1px solid #ddd;">產業類別</th>
              <th style="padding:8px;border:1px solid #ddd;">備註</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
        """
    else:
        body_html = (
            f"<p>今日收盤後，四大指數篩選池（共 {total_scanned} 檔）中無同時符合"
            f"「近 5 日 5 EMA / 10 MA 黃金或死亡交叉」與「近 5 日單日成交量 &gt; 10 日均量 1.5 倍」的標的。</p>"
        )

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = formataddr(("Github-US stock", gmail_user))
    msg["To"] = recipient_addr
    msg.attach(MIMEText(body_html, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(gmail_user, gmail_pass)
        server.sendmail(gmail_user, [recipient_addr], msg.as_string())
    print("Email 已成功寄出！")


def main():
    index_map = {}
    for name, fn in [
        ("S&P 500", fetch_sp500_tickers),
        ("Nasdaq-100", fetch_nasdaq100_tickers),
        ("Dow 30", fetch_dow30_tickers),
        ("SOX", fetch_sox_tickers),
    ]:
        try:
            syms = dedup_tickers(fn())
            print(f"[{name}] 取得 {len(syms)} 檔")
            index_map[name] = syms
        except Exception as e:
            print(f"[{name}] 抓取失敗: {e}")
            index_map[name] = []

    sp500_raw = index_map.get("S&P 500", [])
    other_raw = dedup_tickers(
        index_map.get("Nasdaq-100", [])
        + index_map.get("Dow 30", [])
        + index_map.get("SOX", [])
        + load_backup_tickers()
    )

    union_for_download = dedup_tickers(sp500_raw + other_raw)
    if not union_for_download:
        raise RuntimeError("無法取得任何四大指數成分股清單")

    print(f"開始下載近 1 個月日線（共 {len(union_for_download)} 檔）...")
    data = yf.download(
        union_for_download,
        period="1mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
    )

    sp500_qualified = set(filter_sp500_top150(sp500_raw, data, len(union_for_download))) if sp500_raw else set()
    final_tickers = dedup_tickers([t for t in sp500_raw if t in sp500_qualified] + other_raw)

    print(f"最終篩選池共 {len(final_tickers)} 檔，開始計算交叉與量能條件...")
    candidates = []
    for ticker in final_tickers:
        try:
            df = extract_ticker_df(data, ticker, len(union_for_download))
            res = analyze_stock(ticker, df)
            if res:
                candidates.append(res)
        except Exception as e:
            print(f"{ticker} 處理略過: {e}")

    matched = []
    for item in candidates:
        item["sector"] = get_chinese_sector(item["raw_ticker"])
        matched.append(item)

    # 相同產業放置一起（未分類排最後），同產業內依代號排序
    matched.sort(key=lambda x: (x["sector"] == "未分類", x["sector"], x["ticker"]))

    print(f"篩選完成，共 {len(matched)} 檔符合條件。")
    send_email(matched, len(final_tickers))


if __name__ == "__main__":
    main()
