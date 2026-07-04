# reset_all_data.py
# DANGEROUS: this will delete ALL people and ALL events from the database.

from app.main import get_conn  # reuse same DB connection as the app

def reset_db():
    with get_conn() as conn:
        # 1) Clear events first (they depend on persons)
        conn.execute("DELETE FROM events;")
        # 2) Clear all enrolled people
        conn.execute("DELETE FROM persons;")
        conn.commit()
    print("✅ All rows deleted from 'events' and 'persons' tables.")

if __name__ == "__main__":
    reset_db()