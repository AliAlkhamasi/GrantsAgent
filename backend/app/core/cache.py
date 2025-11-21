import json
import redis
import os
import socket
from dotenv import load_dotenv

# Ladda miljövariabler från .env
load_dotenv()

# Auto-detektera Redis host (Docker vs lokal körning)
def detect_redis_host():
    try:
        socket.gethostbyname("rag_redis")
        print("🧭 Detekterade Redis-container i Docker-nätverk.")
        return "rag_redis"
    except socket.error:
        print("🧭 Redis-container ej nåbar, använder localhost.")
        return "localhost"

# Läs in Redis-konfiguration
REDIS_HOST = os.getenv("REDIS_HOST") or detect_redis_host()
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))

# Initiera klient
try:
    print(f"🔌 Försöker ansluta till Redis på {REDIS_HOST}:{REDIS_PORT} ...")
    redis_client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=0,
        decode_responses=True
    )
    redis_client.ping()
    print("✅ Redis-anslutning OK")
except Exception as e:
    print(f"❌ Kunde inte ansluta till Redis: {e}")
    redis_client = None


def get_chat_history(session_id: str):
    if not redis_client:
        print("⚠️ Redis-klient ej initierad, hoppar över get_chat_history()")
        return None

    try:
        data = redis_client.get(session_id)
        if data:
            print(f"♻️ Redis HIT för session {session_id}")
            return json.loads(data)
        print(f"❌ Redis MISS för session {session_id}")
        return None
    except Exception as e:
        print(f"❌ Redis GET error: {e}")
        return None


def save_chat_history(session_id: str, history):
    if not redis_client:
        print("⚠️ Redis-klient ej initierad, hoppar över save_chat_history()")
        return

    try:
        # default=str gör att t.ex. datetime.date → "2025-11-13"
        redis_client.set(session_id, json.dumps(history, default=str))
        print(f"💾 Sparade chat-historik för session {session_id} ({len(history)} meddelanden)")
    except Exception as e:
        print(f"❌ Redis SET error: {e}")