import os
import sys
from pymilvus import MilvusClient, AnnSearchRequest, RRFRanker, model

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gdrive.gdrive_ingest import jit_ingest_file

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calsol.db")
COLLECTION_GDRIVE = "gdrive"
COLLECTION_GDRIVE_METADATA = "gdrive_metadata"

def get_client_and_model():
    if not os.path.exists(DB_PATH):
        return None, None
    try:
        client = MilvusClient(DB_PATH)
        embedding_fn = model.DefaultEmbeddingFunction()
        return client, embedding_fn
    except:
        return None, None

def search_gdrive(query: str, limit: int = 5) -> str:
    client, embedding_fn = get_client_and_model()
    if not client or not embedding_fn:
        return "GDrive DB not accessible."
        
    try:
        if not client.has_collection(COLLECTION_GDRIVE_METADATA):
            return "GDrive Metadata DB collection has not been created yet."
            
        stats_meta = client.get_collection_stats(COLLECTION_GDRIVE_METADATA)
        if stats_meta.get('row_count', 0) == 0:
            return "GDrive Metadata DB is empty."

        query_dense = embedding_fn.encode_queries([query])[0]
        
        # PHASE A: Search Metadata
        req_dense_meta = AnnSearchRequest(
            data=[query_dense],
            anns_field="vector",
            param={"metric_type": "COSINE", "params": {}},
            limit=3 # Top 3 files
        )
        req_sparse_meta = AnnSearchRequest(
            data=[query],
            anns_field="sparse",
            param={"metric_type": "BM25", "params": {}},
            limit=3
        )
        
        res_meta = client.hybrid_search(
            collection_name=COLLECTION_GDRIVE_METADATA,
            reqs=[req_dense_meta, req_sparse_meta],
            ranker=RRFRanker(k=60),
            limit=3,
            output_fields=["file_id", "filename"]
        )
        
        relevant_files = []
        if res_meta and len(res_meta) > 0:
            for hit in res_meta[0]:
                entity = hit.get('entity', {})
                if 'file_id' in entity:
                    relevant_files.append((entity['file_id'], entity.get('filename')))

        if not relevant_files:
            return "No relevant documents found in Google Drive Metadata."

        print(f"Phase A: Found {len(relevant_files)} relevant files: {[f[1] for f in relevant_files]}")

        # PHASE B: Check Cache & JIT Ingest
        if not client.has_collection(COLLECTION_GDRIVE):
            return "GDrive Cache collection not initialized."
            
        for file_id, filename in relevant_files:
            # Check if this file_id is already in the gdrive collection
            res_cache = client.query(
                collection_name=COLLECTION_GDRIVE,
                filter=f"presentation_id == '{file_id}'",
                limit=1,
                output_fields=["presentation_id"]
            )
            
            if not res_cache:
                print(f"Phase B: File '{filename}' not in cache. Triggering JIT Ingestion...")
                success = jit_ingest_file(file_id)
                if success:
                    print(f"Phase B: Successfully ingested '{filename}'")
                else:
                    print(f"Phase B: Failed to ingest '{filename}'")
            else:
                print(f"Phase B: File '{filename}' already in cache.")

        # PHASE C: Content Search
        stats_cache = client.get_collection_stats(COLLECTION_GDRIVE)
        if stats_cache.get('row_count', 0) == 0:
            return "No content matched your query in the JIT Cache (Cache is empty/Ingestion failed)."
            
        req_dense_cache = AnnSearchRequest(
            data=[query_dense],
            anns_field="vector",
            param={"metric_type": "COSINE", "params": {}},
            limit=limit * 2
        )
        req_sparse_cache = AnnSearchRequest(
            data=[query],
            anns_field="sparse",
            param={"metric_type": "BM25", "params": {}},
            limit=limit * 2
        )
        
        res_cache_search = client.hybrid_search(
            collection_name=COLLECTION_GDRIVE,
            reqs=[req_dense_cache, req_sparse_cache],
            ranker=RRFRanker(k=60),
            limit=limit,
            output_fields=["text", "slide_url", "presentation_title", "context_window"]
        )
        
        if not res_cache_search or len(res_cache_search) == 0:
            return "No content matched your query in the JIT Cache."
            
        results = []
        for hit in res_cache_search[0]:
            entity = hit.get('entity', {})
            title = entity.get('presentation_title', 'Untitled Deck')
            url = entity.get('slide_url', 'No URL')
            text = entity.get('text', '')
            context = entity.get('context_window', '')
            
            output = f"Source: {title} ({url})\nContent: {text}"
            if context:
                output += f"\nBroader Context:\n{context}"
                
            results.append(output + "\n")
            
        return "\n---\n".join(results)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error querying GDrive DB: {e}"

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    print(search_gdrive("battery layout cooling"))
