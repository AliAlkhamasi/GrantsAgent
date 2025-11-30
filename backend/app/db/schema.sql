-- Users
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    name TEXT,
    email TEXT UNIQUE,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Agents (t.ex. Vinnova, Horizon Europe, etc.)
CREATE TABLE IF NOT EXISTS agents (
    id SERIAL PRIMARY KEY,
    name TEXT UNIQUE,
    description TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Conversations
CREATE TABLE IF NOT EXISTS conversations (
    id SERIAL PRIMARY KEY,
    user_id INT REFERENCES users(id),
    agent_id INT REFERENCES agents(id),
    started_at TIMESTAMP DEFAULT NOW()
);

-- Messages
CREATE TABLE IF NOT EXISTS messages (
    id SERIAL PRIMARY KEY,
    conversation_id INT REFERENCES conversations(id),
    sender TEXT CHECK (sender IN ('user', 'agent')),
    content TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Funding Calls / Utlysningar
CREATE TABLE IF NOT EXISTS calls (
    id SERIAL PRIMARY KEY,
    source TEXT,                    -- t.ex. 'vinnova' eller 'horizon'
    title TEXT,
    description TEXT,
    url TEXT,
    deadline DATE,
    taxonomy_tags TEXT[],           -- t.ex. ['AI', 'digital', 'climate']
    embedding vector(1536),
    section_chunks JSONB,        -- ← LÄGG TILL
    search_vector tsvector,         -- pgvector-fältet
    created_at TIMESTAMP DEFAULT NOW()
);