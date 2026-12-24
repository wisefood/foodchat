#!/usr/bin/env python3
"""Run one chat-retention sweep now (see src/retention.py).

Inside the FoodChat pod, which has the database:

    kubectl exec -n wf-prod deploy/foodchat -- \\
        python /app/scripts/apply_retention.py --days 180 --dry-run

Without --days it uses FOODCHAT_RETENTION_DAYS and does nothing when that is
unset. --dry-run counts what would go and deletes nothing. Conversations that
hold a saved plan are never deleted by retention.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=None, help="override FOODCHAT_RETENTION_DAYS")
    parser.add_argument("--dry-run", action="store_true", help="count, do not delete")
    args = parser.parse_args()

    import retention
    from db import SessionLocal

    days = retention.retention_days() if args.days is None else max(0, args.days)
    if not days:
        print("Retention is off (no --days and FOODCHAT_RETENTION_DAYS unset); nothing to do.")
        return 0
    if args.dry_run:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        db = SessionLocal()
        try:
            count = len(retention.expired_session_ids(db, cutoff, limit=10_000_000))
        finally:
            db.close()
        print(f"Would delete {count} conversation(s) inactive for {days}+ days.")
        return 0
    deleted = retention.apply_retention(days)
    print(f"Deleted {deleted} conversation(s) inactive for {days}+ days.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
