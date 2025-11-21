# GrantsBot – Research Funding AI Agent

AI-powered RAG agent for **Swedish** research funding opportunities, plus **Horizon Europe**.

GrantsBot aggregates calls from Swedish funding agencies
(Vinnova, Formas, Forte, Vetenskapsrådet, Energimyndigheten, Tillväxtverket)
and Horizon Europe.

The agent is optimized for Swedish and works to some extent in English, but with noticeably lower quality.

## Features

- **Smart Semantic Search** - OpenAI embeddings + PostgreSQL pgvector
- **Multi-Source Scraping** - 7+ Swedish/European funding agencies
- **Conversation Memory** - Redis-based chat history
- **Structured Data** - Section chunks for better RAG (Budget, Eligibility, Application Process)
- **Real-time Streaming** - FastAPI with Server-Sent Events
- **Intent Detection** - Semantic query understanding
- **Multilingual** - Swedish and English support

## Tech Stack

- **Backend**: FastAPI, Python 3.11+
- **Database**: PostgreSQL 12+ with pgvector extension
- **Cache**: Redis 6.0+
- **LLM**: OpenAI GPT-4o-mini
- **Embeddings**: OpenAI text-embedding-3-small (1536 dimensions)
- **Scraping**: Playwright, BeautifulSoup4, Requests
- **UI**: Streamlit (optional)

## Quick Start

### 1. Installation

```bash
git clone <your-repo-url>
cd grantsbot

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install Playwright browsers
playwright install chromium
```

### 2. PostgreSQL Setup

```bash
# Create database
createdb appdb
psql appdb
```

```sql
-- Install pgvector extension
CREATE EXTENSION vector;

-- Create calls table
CREATE TABLE calls (
    id SERIAL PRIMARY KEY,
    source TEXT,
    title TEXT,
    description TEXT,
    url TEXT,
    deadline DATE,
    taxonomy_tags TEXT[],
    section_chunks JSONB,
    embedding VECTOR(1536),
    created_at TIMESTAMP DEFAULT NOW()
);

-- Create vector index
CREATE INDEX calls_embedding_idx ON calls 
USING ivfflat (embedding vector_cosine_ops);
```

### 3. Redis Setup

```bash
# Ubuntu/Debian
sudo apt-get install redis-server
redis-server

# macOS
brew install redis
brew services start redis

# Docker
docker run -d -p 6379:6379 redis:latest
```

### 4. Environment Configuration

```bash
cp .env.example .env
```

Edit `.env`:

```env
OPENAI_API_KEY=sk-your-api-key

REDIS_HOST=localhost
REDIS_PORT=6379

# Optional DB overrides (defaults usually work)
# DB_HOST=localhost
# DB_PORT=5432
# DB_NAME=appdb
# DB_USER=app
# DB_PASSWORD=your-password
```

### 5. Collect Data

```bash
# Run scrapers to collect grant data
python scrapers/energim_scraper.py
python scrapers/formas_scraper.py
python scrapers/forte_scraper.py
python scrapers/horizon_scraper.py
python scrapers/vinnova_playwright.py
python scrapers/vr_scraper.py
python scrapers/tillvaxt_scraper.py
```

### 6. Generate Embeddings

```bash
# Generate vector embeddings for all grants
python generate_embeddings.py
```

### 7. Run the Application

**API:**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Access at:
- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

**UI (Optional):**
```bash
streamlit run ui.py
```

Opens at http://localhost:8501


## API Usage

### Endpoint: POST /api/chat/stream

**Request:**
```json
{
  "message": "What AI grants are available from Vinnova?",
  "session_id": "optional-session-id"
}
```

**Response:** Server-Sent Events (SSE)

```
data: {"token": "Here"}
data: {"token": " are"}
data: {"token": " some"}
data: {"done": true}
```

**Python Example:**
```python
import requests
import json

response = requests.post(
    "http://localhost:8000/api/chat/stream",
    json={"message": "AI grants vinnova?", "session_id": "test-123"},
    stream=True
)

for line in response.iter_lines():
    if line and line.startswith(b"data: "):
        data = json.loads(line.decode("utf-8")[6:])
        if data.get("token"):
            print(data["token"], end="", flush=True)
```

## Data Sources

| Agency | Scraper | Features |
|--------|---------|----------|
| Energimyndigheten | energim_scraper.py | Playwright, deadline extraction |
| Formas | formas_scraper.py | Accordion extraction, cookies |
| Forte | forte_scraper.py | BeautifulSoup |
| Horizon Europe | horizon_scraper.py | Multi-page navigation |
| Vinnova | vinnova_playwright.py | JavaScript rendering |
| Vetenskapsrådet | vr_scraper.py | BeautifulSoup |
| Tillväxtverket | tillvaxt_scraper.py | BeautifulSoup |

## How It Works

1. **Scrapers** collect grant data from funding agencies
2. **Embeddings** are generated using OpenAI text-embedding-3-small
3. **User query** is embedded and searched against pgvector database
4. **Top-k grants** are retrieved via cosine similarity
5. **GPT-4o-mini** generates response with context from retrieved grants
6. **Response** streams back to user in real-time

## Performance

- **Query Response**: 2-4 seconds (with streaming)
- **Vector Search**: ~50-100ms per query
- **Embedding Generation**: ~1 hour for 3,481 grants (parallel)
- **Scraping**: 5-15 minutes per agency

## Development

### Running Tests

```bash
pytest
```

### Code Formatting

```bash
black .
flake8 .
mypy app/
```

## Deployment

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
RUN playwright install chromium
RUN playwright install-deps chromium
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Scrapers 

Run the scrapers manually or via cron 1–2 times per week, depending on how fresh you want the data.

### Generate embeddings after scraping

Run `generate_embeddings.py` after scraping, or when you’ve added a lot of new calls.
You usually only need this 1–2 times per week (or even more rarely).

## Troubleshooting

### Import Errors

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### PostgreSQL Connection

Check pgvector extension:
```sql
\dx  -- Should show 'vector'
```

### Redis Connection

```bash
redis-cli ping  # Should return PONG
```

### Playwright Issues

```bash
playwright install chromium
```

## License

MIT License

## Contact

For questions or support, open an issue on GitHub.
