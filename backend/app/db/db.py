import psycopg2
from psycopg2.extras import RealDictCursor
import os

DB_CONFIG = {
    "dbname": os.getenv("POSTGRES_DB", "appdb"),
    "user": os.getenv("POSTGRES_USER", "app"),
    "password": os.getenv("POSTGRES_PASSWORD", "app"),
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": os.getenv("POSTGRES_PORT", "5432"),
}

def get_connection():
    """Return a PostgreSQL connection with RealDictCursor."""
    conn = psycopg2.connect(**DB_CONFIG, cursor_factory=RealDictCursor)
    return conn

def test_connection():
    """Quick check that DB is reachable."""
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT '✅ Connected to PostgreSQL with pgvector' AS status;")
        print(cur.fetchone()["status"])
        cur.close()
        conn.close()
    except Exception as e:
        print("❌ Database connection failed:", e)

if __name__ == "__main__":
    test_connection()