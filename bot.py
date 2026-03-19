
"""
Bot de Sinais de Trade - Perpétuos Bybit
Envia sinais de Long/Short no Telegram com entrada, TP e SL
Indicadores: RSI, MACD, EMA, Volume | Timeframe: 15m
"""

import os
import time
import logging
import requests
import pandas as pd
import numpy as np
from datetime import datetime

# ─────────────────────────────────────────────
#  CONFIGURAÇÕES — via variáveis de ambiente
# ─────────────────────────────────────────────
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT",
    "BNBUSDT", "XRPUSDT", "DOGEUSDT"
]

TIMEFRAME = "15"
INTERVAL_SECONDS = 60 * 15

RSI_PERIOD = 14
RSI_OVERSOLD = 35
RSI_OVERBOUGHT = 65
EMA_FAST = 9
EMA_SLOW = 21
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
VOLUME_MULT = 1.2

TP_PERCENT = 3.0
SL_PERCENT = 1.5

# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


def get_klines(symbol: str, interval: str = "15", limit: int = 100) -> pd.DataFrame | None:
    url = "https://api.bybit.com/v5/market/kline"
    params = {"symbol": symbol, "interval": interval, "limit": limit, "category": "linear"}
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()["result"]["list"]
        df = pd.DataFrame(data, columns=[
            "open_time", "open", "high", "low", "close", "volume", "quote_volume"
        ])
        df = df.iloc[::-1].reset_index(drop=True)  # Bybit retorna ordem inversa
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        return df
    except Exception as e:
        log.error(f"Erro ao buscar klines de {symbol}: {e}")
        return None


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["rsi"] = calc_rsi(df["close"], RSI_PERIOD)
    df["ema_fast"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    df["macd"], df["macd_signal"], df["macd_hist"] = calc_macd(
        df["close"], MACD_FAST, MACD_SLOW, MACD_SIGNAL
    )
    df["vol_avg"] = df["volume"].rolling(20).mean()
    return df


def get_signal(df: pd.DataFrame) -> str | None:
    last = df.iloc[-1]
    prev = df.iloc[-2]

    rsi = last["rsi"]
    macd_cross_up = prev["macd"] < prev["macd_signal"] and last["macd"] > last["macd_signal"]
    macd_cross_down = prev["macd"] > prev["macd_signal"] and last["macd"] < last["macd_signal"]
    ema_bullish = last["ema_fast"] > last["ema_slow"]
    ema_bearish = last["ema_fast"] < last["ema_slow"]
    high_volume = last["volume"] > last["vol_avg"] * VOLUME_MULT

    score_long = sum([rsi < RSI_OVERSOLD, macd_cross_up, ema_bullish, high_volume])
    score_short = sum([rsi > RSI_OVERBOUGHT, macd_cross_down, ema_bearish, high_volume])

    if score_long >= 3:
        return "LONG"
    if score_short >= 3:
        return "SHORT"
    return None


def calc_tp_sl(price: float, direction: str) -> tuple[float, float]:
    if direction == "LONG":
        tp = round(price * (1 + TP_PERCENT / 100), 4)
        sl = round(price * (1 - SL_PERCENT / 100), 4)
    else:
        tp = round(price * (1 - TP_PERCENT / 100), 4)
        sl = round(price * (1 + SL_PERCENT / 100), 4)
    return tp, sl


def send_telegram(message: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        r.raise_for_status()
        log.info("Mensagem enviada ao Telegram.")
    except Exception as e:
        log.error(f"Erro ao enviar Telegram: {e}")


def format_signal(symbol, direction, price, tp, sl, rsi):
    emoji = "🟢 LONG" if direction == "LONG" else "🔴 SHORT"
    arrow = "📈" if direction == "LONG" else "📉"
    now = datetime.now().strftime("%d/%m %H:%M")
    return (
        f"{arrow} <b>SINAL DE {emoji}</b>\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"🪙 Par: <b>{symbol}</b> | Perpétuo\n"
        f"⏱ Timeframe: <b>15m</b>\n"
        f"🕐 Horário: {now}\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"💵 Entrada: <b>${price:,.4f}</b>\n"
        f"✅ Take Profit: <b>${tp:,.4f}</b> (+{TP_PERCENT}%)\n"
        f"❌ Stop Loss: <b>${sl:,.4f}</b> (-{SL_PERCENT}%)\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"📊 RSI: {rsi:.1f} | EMA {EMA_FAST}/{EMA_SLOW} | MACD | Volume\n"
        f"⚠️ <i>Use gestão de risco. Não é recomendação financeira.</i>"
    )


def format_status_report(results, cycle):
    now = datetime.now().strftime("%d/%m %H:%M")
    lines = [f"📡 <b>RELATÓRIO #{cycle}</b> — {now}", "━━━━━━━━━━━━━━━━━"]

    signals_found = [r for r in results if r.get("signal")]
    if signals_found:
        lines.append("🚨 <b>SINAIS ATIVOS:</b>")
        for r in signals_found:
            emoji = "🟢" if r["signal"] == "LONG" else "🔴"
            lines.append(f"  {emoji} <b>{r['symbol']}</b> → {r['signal']} | ${r['price']:,.4f} | RSI {r['rsi']:.1f}")
        lines.append("")

    lines.append("📊 <b>TODOS OS PARES:</b>")
    for r in results:
        if r.get("error"):
            lines.append(f"  ⚠️ {r['symbol']}: erro ao buscar dados")
            continue
        trend = "↑" if r["ema_bullish"] else "↓"
        macd_str = "▲" if r["macd_bull"] else "▼"
        vol_str = "🔥" if r["high_vol"] else "  "
        sig_str = "🟢 LONG" if r["signal"] == "LONG" else "🔴 SHORT" if r["signal"] == "SHORT" else "⚪ aguardando"
        lines.append(f"  {vol_str}<b>{r['symbol']}</b> ${r['price']:,.2f} | RSI {r['rsi']:.0f} | EMA{trend} MACD{macd_str} | {sig_str}")

    lines.append("━━━━━━━━━━━━━━━━━")
    lines.append("⏱ Próximo relatório em 15 minutos")
    return "\n".join(lines)


def run():
    log.info("🤖 Bot de sinais iniciado!")
    send_telegram(
        "🤖 <b>Bot de Sinais Ativo!</b>\n"
        "Monitorando perpétuos na Bybit (15m)...\n"
        "Relatórios a cada 15 minutos, 24h por dia.\n\n"
        "Pares: " + ", ".join(SYMBOLS)
    )

    last_signal: dict[str, str] = {}
    cycle = 0

    while True:
        cycle += 1
        results = []

        for symbol in SYMBOLS:
            try:
                df = get_klines(symbol, TIMEFRAME, limit=100)
                if df is None or len(df) < 50:
                    results.append({"symbol": symbol, "error": True})
                    continue

                df = add_indicators(df)
                last = df.iloc[-1]
                signal = get_signal(df)

                entry = {
                    "symbol": symbol, "signal": signal,
                    "price": last["close"], "rsi": last["rsi"],
                    "ema_bullish": last["ema_fast"] > last["ema_slow"],
                    "macd_bull": last["macd"] > last["macd_signal"],
                    "high_vol": last["volume"] > last["vol_avg"] * VOLUME_MULT,
                    "error": False,
                }
                results.append(entry)

                if signal and last_signal.get(symbol) != signal:
                    tp, sl = calc_tp_sl(last["close"], signal)
                    msg = format_signal(symbol, signal, last["close"], tp, sl, last["rsi"])
                    send_telegram(msg)
                    last_signal[symbol] = signal
                    log.info(f"Sinal {signal} enviado para {symbol} @ ${last['close']}")

            except Exception as e:
                log.error(f"Erro processando {symbol}: {e}")
                results.append({"symbol": symbol, "error": True})

        report = format_status_report(results, cycle)
        send_telegram(report)
        log.info(f"Relatório #{cycle} enviado.")
        log.info(f"⏳ Aguardando {INTERVAL_SECONDS // 60} minutos...")
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    run()
