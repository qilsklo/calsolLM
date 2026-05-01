import os
import glob
import re
from pymilvus import MilvusClient, FieldSchema, CollectionSchema, DataType, model, Function, FunctionType
from tqdm import tqdm

DB_PATH = "calsol.db"
COLLECTION_WIKI = "wiki"
WIKI_DIR = "graphview/pages"

def init_wiki_collection(client):
    if not client.has_collection(collection_name=COLLECTION_WIKI):
        bm25_function = Function(
            name="text_bm25_emb",
            input_field_names=["text"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25,
        )

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768),
            FieldSchema(name="sparse", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
            FieldSchema(name="url", dtype=DataType.VARCHAR, max_length=2048),
            FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=512),
        ]

        schema = CollectionSchema(fields, description="Wiki Data", functions=[bm25_function])
        client.create_collection(
            collection_name=COLLECTION_WIKI,
            schema=schema,
        )

        index_params = client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        client.create_index(collection_name=COLLECTION_WIKI, index_params=index_params)
        print(f"Collection '{COLLECTION_WIKI}' created.")
    else:
        print(f"Collection '{COLLECTION_WIKI}' already exists. We will append to it.")

def chunk_text(text, max_words=300):
    # Simple chunking by paragraphs, then splitting long paragraphs by words
    chunks = []
    paragraphs = text.split('\n\n')
    current_chunk = []
    current_words = 0
    
    for p in paragraphs:
        p_clean = p.strip()
        if not p_clean:
            continue
            
        words = p_clean.split()
        if current_words + len(words) > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_words = 0
                
            # If a single paragraph is longer than max_words, chunk it directly
            if len(words) > max_words:
                for i in range(0, len(words), max_words):
                    chunks.append(" ".join(words[i:i+max_words]))
            else:
                current_chunk.extend(words)
                current_words += len(words)
        else:
            current_chunk.extend(words)
            current_words += len(words)
            
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return chunks

def ingest_wiki():
    client = MilvusClient(DB_PATH)
    init_wiki_collection(client)
    
    embedding_fn = model.DefaultEmbeddingFunction()
    
    files = glob.glob(os.path.join(WIKI_DIR, "*.txt"))
    print(f"Found {len(files)} wiki pages.")
    
    # Process in batches to save memory
    batch_size = 200
    all_chunks = []
    
    total_chunks_inserted = 0
    
    for i in tqdm(range(0, len(files), batch_size)):
        batch_files = files[i:i+batch_size]
        batch_chunks = []
        
        for file_path in batch_files:
            title = os.path.basename(file_path).replace('.txt', '')
            url = f"wiki://{title.replace(' ', '_')}"
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            except UnicodeDecodeError:
                with open(file_path, 'r', encoding='latin-1') as f:
                    content = f.read()
                    
            # Basic cleanup of wikitext if needed (optional, keeping it raw is also fine for DB)
            # We'll just remove huge blocks of empty lines
            content = re.sub(r'\n{3,}', '\n\n', content)
            
            text_chunks = chunk_text(content, max_words=250)
            
            for text in text_chunks:
                # Add context to chunk
                contextual_text = f"Title: {title}\n\n{text}"
                batch_chunks.append({
                    "text": contextual_text,
                    "url": url,
                    "title": title
                })
                
        if not batch_chunks:
            continue
            
        # Embed and insert
        docs = [c["text"] for c in batch_chunks]
        vectors = embedding_fn.encode_documents(docs)
        
        for j in range(len(batch_chunks)):
            batch_chunks[j]["vector"] = vectors[j]
            
        client.insert(collection_name=COLLECTION_WIKI, data=batch_chunks)
        total_chunks_inserted += len(batch_chunks)
        
    print(f"Done! Inserted {total_chunks_inserted} chunks into wiki collection.")

if __name__ == "__main__":
    ingest_wiki()
