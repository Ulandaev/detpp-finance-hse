"""
Скачивает последние N дней дневных aggTrades BTC/USDT с Binance Data Portal.

Запуск:
    python experiments/btc/scripts/download_data.py

Данные сохраняются в experiments/btc/data/raw/
Уже скачанные файлы пропускаются автоматически.
"""

import sys
import requests
from datetime import datetime, timedelta
from pathlib import Path
from tqdm import tqdm

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
BASE_URL = "https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT"
DAYS = 360


def download_file(url: str, save_path: Path) -> bool:
    if save_path.exists():
        return True  # already exists, skip silently

    r = requests.get(url, stream=True, timeout=60)
    if r.status_code == 404:
        tqdm.write(f"  not found (404): {save_path.name} — skipping")
        return False
    r.raise_for_status()

    tmp_path = save_path.with_suffix(".tmp")
    total = int(r.headers.get("content-length", 0))
    with open(tmp_path, "wb") as f, tqdm(
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=save_path.name,
        leave=False,
        ncols=80,
    ) as bar:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
            bar.update(len(chunk))

    tmp_path.rename(save_path)  # атомарно: только после полной записи
    return True


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Последние DAYS дней (не включая сегодня — данные за сегодня ещё неполные)
    end_date = datetime.utcnow().date() - timedelta(days=1)
    dates = [end_date - timedelta(days=i) for i in range(DAYS - 1, -1, -1)]

    already = sum(
        1 for d in dates
        if (RAW_DIR / f"BTCUSDT-aggTrades-{d.strftime('%Y-%m-%d')}.zip").exists()
    )
    to_download = DAYS - already

    print(f"Period : {dates[0]} — {dates[-1]}  ({DAYS} days)")
    print(f"Already: {already} files cached, need to download: {to_download}")
    print(f"Save dir: {RAW_DIR}\n")

    downloaded = 0
    skipped = 0
    with tqdm(total=DAYS, unit="day", ncols=80, desc="Overall") as overall:
        for date in dates:
            date_str = date.strftime("%Y-%m-%d")
            filename = f"BTCUSDT-aggTrades-{date_str}.zip"
            save_path = RAW_DIR / filename

            ok = download_file(f"{BASE_URL}/{filename}", save_path)
            if save_path.exists() and ok:
                downloaded += 1
                size_mb = save_path.stat().st_size / 1024 / 1024
                overall.set_postfix(last=date_str, size=f"{size_mb:.1f}MB")
            else:
                skipped += 1
            overall.update(1)

    print(f"\nDone: {downloaded} files present ({skipped} skipped/missing)")
    if downloaded == 0:
        print("ERROR: No files downloaded. Check your internet connection.")
        sys.exit(1)


if __name__ == "__main__":
    main()
