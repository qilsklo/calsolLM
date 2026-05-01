import os

def search_slack(query: str, limit: int = 5) -> str:
    token = os.getenv("SLACK_USER_TOKEN")
    if not token:
        return "Slack API token not found in environment. Cannot search Slack."
        
    if "in:#" not in query:
        query = f"{query} in:#electrical"
        
    try:
        from slack_sdk import WebClient
        client = WebClient(token=token)
        
        # Note: search.messages requires a user token (xoxp-) in most workspaces
        response = client.search_messages(query=query, count=limit)
        
        if not response.get('ok'):
            return f"Slack API Error: {response.get('error')}"
            
        messages = response.get('messages', {}).get('matches', [])
        if not messages:
            return "No relevant Slack messages found."
            
        results = []
        for msg in messages:
            text = msg.get('text', '')
            user = msg.get('username', 'Unknown User')
            channel = msg.get('channel', {}).get('name', 'unknown-channel')
            results.append(f"Source: Slack #{channel} (@{user})\nContent: {text}\n")
            
        return "\n---\n".join(results)
    except Exception as e:
        return f"Error querying Slack API: {e}"

if __name__ == "__main__":
    print(search_slack("battery"))
