"""
reset_db.py — Wipe face_tracker.db when switching recognizer backends.

Usage:
    python reset_db.py             # wipe faces + events
    python reset_db.py --keep-events
    python reset_db.py --dry-run
"""

import sqlite3, pickle, argparse
from collections import Counter

DB = "face_tracker.db"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-events", action="store_true")
    parser.add_argument("--dry-run",     action="store_true")
    args = parser.parse_args()

    conn = sqlite3.connect(DB)
    rows = conn.execute("SELECT id, embedding FROM faces").fetchall()
    dims = []
    for _, blob in rows:
        try:
            dims.append(pickle.loads(blob).flatten().shape[0])
        except Exception:
            dims.append(-1)

    print(f"\nDB: {DB}")
    print(f"  Faces      : {len(rows)}")
    print(f"  Dimensions : {dict(Counter(dims))}")

    if not rows:
        print("Already empty."); conn.close(); return
    if args.dry_run:
        print("Dry run — no changes."); conn.close(); return

    conn.execute("DELETE FROM faces")
    if not args.keep_events:
        conn.execute("DELETE FROM events")
    conn.commit(); conn.close()
    print("Done. Run main.py — fresh embeddings will be registered.")

if __name__ == "__main__":
    main()