import os
from pymilvus import MilvusClient, AnnSearchRequest, RRFRanker, model

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calsol.db")
COLLECTION_WIKI = "wiki"

def get_client_and_model():
    if not os.path.exists(DB_PATH):
        return None, None
    try:
        client = MilvusClient(DB_PATH)
        embedding_fn = model.DefaultEmbeddingFunction()
        return client, embedding_fn
    except:
        return None, None

def search_wiki(query: str, limit: int = 5) -> str:
    client, embedding_fn = get_client_and_model()
    if not client or not embedding_fn:
        return "Wiki DB not accessible."
        
    try:
        if not client.has_collection(COLLECTION_WIKI):
            return "Wiki DB collection has not been created or populated yet."
            
        stats = client.get_collection_stats(COLLECTION_WIKI)
        if stats.get('row_count', 0) == 0:
            return "Wiki DB is empty."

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
            collection_name=COLLECTION_WIKI,
            reqs=reqs,
            ranker=ranker,
            limit=limit,
            output_fields=["text", "url", "title"]
        )
        
        if not res or len(res) == 0:
            return "No results found in Wiki."
            
        results = []
        for hit in res[0]:
            entity = hit.get('entity', {})
            title = entity.get('title', 'Untitled')
            url = entity.get('url', 'No URL')
            text = entity.get('text', '')
            results.append(f"Source: {title} ({url})\nContent: {text}\n")
            
        return "\n---\n".join(results)
    except Exception as e:
        return f"Error querying Wiki DB: {e}"

if __name__ == "__main__":
    print(search_wiki("motor"))
