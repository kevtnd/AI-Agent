"""Explicit connection test, independent of price collection. No credentials logged."""
import os
from cloud_run import send_telegram

if __name__ == '__main__':
    try:
        status = send_telegram('Forex Agent: Telegram connection test only. No TDI signal or order.',
                               os.getenv('TELEGRAM_BOT_TOKEN'), os.getenv('TELEGRAM_CHAT_ID'))
        print('Telegram:', status)
        if status != 'sent':
            raise SystemExit(1)
    except RuntimeError as exc:
        print(str(exc))
        raise SystemExit(1)
