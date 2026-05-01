import os
from pymilvus import MilvusClient, AnnSearchRequest, RRFRanker, model

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calsol.db")
COLLECTION_WEB = "calsol"

def get_client_and_model():
    if not os.path.exists(DB_PATH):
        return None, None
    try:
        client = MilvusClient(DB_PATH)
        embedding_fn = model.DefaultEmbeddingFunction()
        return client, embedding_fn
    except Exception as e:
        print(f"Error initializing Milvus: {e}")
        return None, None

def search_confluence(query: str, limit: int = 5) -> str:
    client, embedding_fn = get_client_and_model()
    if not client or not embedding_fn:
        return "Confluence DB not accessible."
        
    try:
        # Check if collection exists
        if not client.has_collection(COLLECTION_WEB):
            return f"Collection {COLLECTION_WEB} does not exist."
            
        stats = client.get_collection_stats(COLLECTION_WEB)
        if stats.get('row_count', 0) == 0:
            return "Confluence DB is empty."

        query_dense = embedding_fn.encode_queries([query])[0]
        
        req_dense = AnnSearchRequest(
            data=[query_dense],
            anns_field="vector",
            param={"metric_type": "COSINE", "params": {}},
            limit=limit * 2
        )
        
        req_sparse = AnnSearchRequest(
            data=[query],
            anns_field="sparse",
            param={"metric_type": "BM25", "params": {}},
            limit=limit * 2
        )
        
        reqs = [req_dense, req_sparse]
        ranker = RRFRanker(k=60)
        
        res = client.hybrid_search(
            collection_name=COLLECTION_WEB,
            reqs=reqs,
            ranker=ranker,
            limit=limit,
            output_fields=["text", "url", "site_name", "heading"]
        )
        
        if not res or len(res) == 0:
            return "No results found in Confluence."
            
        results = []
        for hit in res[0]:
            entity = hit.get('entity', {})
            heading = entity.get('heading', 'Untitled')
            url = entity.get('url', 'No URL')
            text = entity.get('text', '')
            results.append(f"Source: {heading} ({url})\nContent: {text}\n")
            
        return "\n---\n".join(results)
    except Exception as e:
        return f"Error querying Confluence DB: {e}"

if __name__ == "__main__":
    print(search_confluence("motor"))
