"""
Embedding Generator
"""

import os
import time
import json
import psycopg2
from psycopg2.extras import RealDictCursor
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DB_CONFIG = {
    "dbname": "appdb",
    "user": "app",
    "password": "app",
    "host": "localhost",
    "port": 5432,
}

MODEL = "text-embedding-3-small"
MAX_WORKERS = 10  # Process 10 grants in parallel
BATCH_SIZE = 50   # Fetch 50 grants at a time

def get_connection():
    return psycopg2.connect(**DB_CONFIG, cursor_factory=RealDictCursor)

def fetch_unembedded_calls(limit=BATCH_SIZE):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, title, description, section_chunks
        FROM calls
        WHERE embedding IS NULL
        LIMIT %s;
    """, (limit,))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def update_embedding(call_id: int, embedding):
    """Save embedding to database."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE calls
        SET embedding = %s
        WHERE id = %s;
    """, (embedding, call_id))
    conn.commit()
    cur.close()
    conn.close()

def prepare_text_for_embedding(row):
    """
    Prepare text for embedding
    """
    title = row.get("title", "")
    desc = row.get("description", "") or ""
    chunks = row.get("section_chunks")
    
    # Combine section_chunks if available
    if chunks and isinstance(chunks, (list, dict)):
        if isinstance(chunks, str):
            try:
                chunks = json.loads(chunks)
            except:
                chunks = []
        
        if isinstance(chunks, list):
            section_text = []
            for c in chunks:
                if isinstance(c, dict):
                    heading = c.get("heading", "")
                    content = c.get("content", "")
                    if heading and content:
                        section_text.append(f"{heading}:\n{content}")
                    elif content:
                        section_text.append(content)
            
            if section_text:
                desc += "\n\n" + "\n\n".join(section_text)
    
    # Combine title and description
    full_text = f"{title}\n\n{desc}".strip()
    
    #Max 18,000 chars (~7200 tokens at 2.5 chars/token)
    #This ensures we never exceed 8191 token limit
    if len(full_text) > 10000:
        full_text = full_text[:10000] 
    
    return full_text

def smart_chunk_text(text: str, max_tokens: int = 7000):
    """
    Smart chunking that respects text structure.
    OpenAI's text-embedding-3-small supports up to 8191 tokens.
    We use ~7500 to be VERY safe (1 token ≈ 4 chars in English, ~2.5 in Swedish).
    """
    max_chars = max_tokens * 2.0  # Very conservative estimate for Swedish (18,750 chars)
    
    if len(text) <= max_chars:
        return [text]
    
    chunks = []
    
    # Try to split on double newlines (sections)
    sections = text.split('\n\n')
    current_chunk = []
    current_length = 0
    
    for section in sections:
        section = section.strip()
        if not section:
            continue
        
        section_length = len(section) + 2  # +2 for \n\n
        
        # If single section is too long, split it further
        if section_length > max_chars:
            if current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = []
                current_length = 0
            
            # Split long section on sentences
            sentences = section.replace('\n', ' ').split('. ')
            sent_chunk = []
            sent_length = 0
            
            for sent in sentences:
                sent_with_period = sent.strip() + '. '
                if sent_length + len(sent_with_period) > max_chars:
                    if sent_chunk:
                        chunks.append(' '.join(sent_chunk))
                    sent_chunk = [sent_with_period]
                    sent_length = len(sent_with_period)
                else:
                    sent_chunk.append(sent_with_period)
                    sent_length += len(sent_with_period)
            
            if sent_chunk:
                chunks.append(' '.join(sent_chunk))
            continue
        
        # Add section to current chunk if it fits
        if current_length + section_length > max_chars:
            if current_chunk:
                chunks.append('\n\n'.join(current_chunk))
            current_chunk = [section]
            current_length = section_length
        else:
            current_chunk.append(section)
            current_length += section_length
    
    # Add last chunk
    if current_chunk:
        chunks.append('\n\n'.join(current_chunk))
    
    return chunks

def generate_embeddings_batch(texts: list, max_retries: int = 3):
    """
    Generate embeddings for multiple texts in one API call.
    """
    if not texts:
        return []
    
    for retry in range(max_retries):
        try:
            response = client.embeddings.create(
                input=texts,
                model=MODEL,
                timeout=60.0
            )
            
            embeddings = [item.embedding for item in response.data]
            return embeddings
            
        except Exception as e:
            error_msg = str(e).lower()
            
            if "rate" in error_msg or "429" in error_msg:
                wait_time = (2 ** retry) * 5
                print(f"   ⚠️ Rate limit, waiting {wait_time}s (attempt {retry+1}/{max_retries})")
                time.sleep(wait_time)
            elif retry < max_retries - 1:
                print(f"   ⚠️ Batch error: {e}, retrying ({retry+1}/{max_retries})")
                time.sleep(2 * (retry + 1))
            else:
                raise
    
    raise ValueError(f"Failed to generate embeddings after {max_retries} attempts")

def generate_embedding_for_call(row):
    """
    Generate embedding for a single call.
    Uses chunking and averaging if text is too long.
    """
    call_id = row["id"]
    
    # Prepare text
    text = prepare_text_for_embedding(row)
    
    if not text.strip():
        raise ValueError("Empty text")
    
    # Chunk if necessary
    chunks = smart_chunk_text(text)
    
    if len(chunks) == 1:
        # Single chunk - simple case
        embeddings = generate_embeddings_batch([chunks[0]])
        return embeddings[0]
    
    else:
        # Multiple chunks - batch embed and average
        print(f"   📦 {len(chunks)} chunks for ID={call_id}")
        embeddings = generate_embeddings_batch(chunks)
        
        # Average all chunk embeddings
        avg_embedding = np.mean(np.array(embeddings), axis=0)
        return avg_embedding.tolist()

def process_call(row):
    """
    Process a single call: generate embedding and save to DB.
    This function is called in parallel by ThreadPoolExecutor.
    """
    call_id = row["id"]
    title = row.get("title", "")[:50]
    
    try:
        embedding = generate_embedding_for_call(row)
        update_embedding(call_id, embedding)
        return {"id": call_id, "title": title, "success": True}
        
    except Exception as e:
        return {"id": call_id, "title": title, "success": False, "error": str(e)}

def main():
    print("\n" + "="*70)
    print("🚀 ULTRA-FAST EMBEDDING GENERATOR")
    print("="*70)
    print(f"⚡ Parallel workers: {MAX_WORKERS}")
    print(f"📦 Batch size: {BATCH_SIZE}")
    print(f"🌍 NO TRANSLATION - Using multilingual embeddings directly!")
    print("="*70 + "\n")
    
    total_processed = 0
    total_failed = 0
    start_time = time.time()
    
    while True:
        rows = fetch_unembedded_calls()
        if not rows:
            break
        
        print(f"🔍 Processing batch of {len(rows)} calls...\n")
        
        # Process calls in parallel
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(process_call, row): row for row in rows}
            
            for future in as_completed(futures):
                result = future.result()
                
                if result["success"]:
                    total_processed += 1
                    print(f"✅ [{total_processed}] ID={result['id']} - {result['title']}...")
                else:
                    total_failed += 1
                    print(f"❌ [{total_failed}] ID={result['id']} - Error: {result['error']}")
        
        # Progress update
        elapsed = time.time() - start_time
        rate = total_processed / elapsed if elapsed > 0 else 0
        print(f"\n📊 Progress: {total_processed} processed, {total_failed} failed")
        print(f"⚡ Rate: {rate:.1f} embeddings/second")
        print(f"⏱️  Elapsed time: {elapsed/60:.1f} minutes\n")
        
        time.sleep(1)  # Brief pause between batches
    
    # Final summary
    total_time = time.time() - start_time
    print("\n" + "="*70)
    print("✅ ALL EMBEDDINGS COMPLETE!")
    print("="*70)
    print(f"📊 Processed: {total_processed}")
    print(f"❌ Failed: {total_failed}")
    print(f"⏱️  Total time: {total_time/60:.1f} minutes ({total_time/3600:.1f} hours)")
    if total_processed > 0:
        print(f"⚡ Average rate: {total_processed/total_time:.2f} embeddings/second")
    print("="*70 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
        print("Run again to continue from where you left off!")