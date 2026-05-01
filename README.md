# CalSol Multi-Source RAG Agent

A Retrieval-Augmented Generation (RAG) agent that seamlessly integrates and searches across CalSol's engineering data sources to answer technical queries.

## Supported Data Sources
The agent successfully indexes and retrieves data from all four core platforms:
- **Wiki**: Local Wikipedia pages (Ingested via `wiki_ingest.py`).
- **Google Drive**: Continuous synchronization of drive files and metadata.
- **Confluence**: Continuous synchronization of engineering documentation.
- **Slack**: Integration with club communications.

## How to Run the Server
To keep the agent operational and ensure the database remains fresh, the server requires two main scripts to be running:

1. **The Sync Daemon (Run 24/7)**
   This script continuously polls Confluence and Google Drive to fetch new metadata and keep the local Milvus vector database (`calsol.db`) up to date. This must run in the background 24/7.
   ```bash
   python sync_daemon.py
   ```

2. **The RAG Entry Point**
   This script handles the LangGraph execution and is the main entry point for processing user queries.
   ```bash
   python search_graph.py
   ```

---

## ⚠️ Important Warning: API Limitations
At the moment, **Soham Kulkarni pays for the Google Gemini API tokens**. 

**This needs to be fixed.** The application's usage will be heavily limited until a permanent club billing account or dedicated API quota is established to cover the LLM and embedding costs.
