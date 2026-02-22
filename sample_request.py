import requests
from datetime import datetime, timedelta
import random

URL = "http://localhost:8000/predict"


def generate_candles(n=60):
    """Generate n realistic-looking minute candles."""
    candles = []
    price = 131.0
    base_time = datetime(2015, 2, 2, 9, 15)
    volume_base = 90000

    for i in range(n):
        change = random.uniform(-0.3, 0.35)
        open_p  = round(price, 2)
        close_p = round(price + change, 2)
        high_p  = round(max(open_p, close_p) + random.uniform(0, 0.2), 2)
        low_p   = round(min(open_p, close_p) - random.uniform(0, 0.2), 2)
        vol     = int(volume_base + random.uniform(-20000, 40000))
        ts      = (base_time + timedelta(minutes=i)).strftime("%d-%m-%Y %H:%M")

        candles.append({
            "date":   ts,
            "open":   open_p,
            "high":   high_p,
            "low":    low_p,
            "close":  close_p,
            "volume": vol,
        })
        price = close_p

    return candles


def main():
    candles = generate_candles(60)

    print(f"Sending {len(candles)} candles to {URL}")
    print(f"First candle: {candles[0]}")
    print(f"Last  candle: {candles[-1]}\n")

    try:
        resp = requests.post(URL, json={"candles": candles}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        print("─" * 40)
        print(f"  Signal     : {data['signal']}")
        print(f"  Confidence : {data['confidence']:.4f}")
        print(f"  Model Used : {data['model_used']}")
        print("─" * 40)

    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect. Is the server running?")
        print("  Start with: uvicorn src.api:app --host 0.0.0.0 --port 8000")
    except requests.exceptions.HTTPError as e:
        print(f"HTTP ERROR {resp.status_code}: {e}")
        print("Detail:", resp.json())
    except Exception as e:
        print(f"ERROR: {e}")


if __name__ == "__main__":
    main()