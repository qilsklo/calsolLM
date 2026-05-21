import os
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import google.genai as genai
from tools.slack_tool import search_slack
from tools.confluence_tool import search_confluence
from tools.wiki_tool import search_wiki
from tools.gdrive_tool import search_gdrive

class AgentState(TypedDict):
    user_query: str
    chat_history: list
    slack_results: str
    wiki_results: str
    confluence_results: str
    gdrive_results: str
    final_report: str
    get_fresh_context: bool

def start_node(state: AgentState):
    print("-> Initializing Search Agent...")
    return {}

def node_slack(state: AgentState):
    print("-> Querying Slack...")
    results = search_slack(state['user_query'])
    return {"slack_results": results}

def node_wiki(state: AgentState):
    print("-> Querying Wiki DB...")
    results = search_wiki(state['user_query'])
    return {"wiki_results": results}

def node_confluence(state: AgentState):
    print("-> Querying Confluence DB...")
    results = search_confluence(state['user_query'])
    return {"confluence_results": results}

def node_gdrive(state: AgentState):
    print("-> Querying GDrive DB...")
    results = search_gdrive(state['user_query'])
    return {"gdrive_results": results}

def node_aggregator(state: AgentState):
    print("-> Aggregating results..." if not state.get("chat_history") else "-> Processing follow-up...")
    
    context = f"""
    --- SLACK ---
    {state.get('slack_results', 'No results')}
    
    --- WIKI ---
    {state.get('wiki_results', 'No results')}
    
    --- CONFLUENCE ---
    {state.get('confluence_results', 'No results')}
    
    --- GDRIVE ---
    {state.get('gdrive_results', 'No results')}
    """
    
    prompt = f"""You are an expert engineer advising the CalSol solar car team.
Your goal is to consult and advise an engineer on the team who requires information to solve a problem.

--- INSTRUCTIONS ---
1. Be Concise: The user is likely in the field or driving. Provide the most critical information FIRST in a short TL;DR. Keep the entire response as brief as possible.
2. No Hallucinations: NEVER hallucinate or assume people's names or identities (e.g., who is driving) unless explicitly stated in the context.
3. Synthesize & Honesty: Combine information from sources. If a topic is missing, briefly state it's not in the documentation.
4. Engineering Inference: Provide a brief engineering analysis only if necessary, using general principles.
5. Citations: Cite the specific source inline (e.g. [Slack], [Wiki]).
6. Tone: Direct, concise, technical, and authoritative. Avoid long essays.

--- CONTEXT ---
{context}
"""

    chat_history = state.get("chat_history", [])
    
    messages = []
    if not chat_history:
        messages.append({"role": "user", "parts": [{"text": prompt + "\n--- USER QUERY ---\n" + state['user_query']}]})
    else:
        messages = list(chat_history)
        if state.get("get_fresh_context", False):
            followup_prompt = f"""--- NEW CONTEXT ---
{context}

--- USER QUERY ---
{state['user_query']}"""
            messages.append({"role": "user", "parts": [{"text": followup_prompt}]})
        else:
            messages.append({"role": "user", "parts": [{"text": state['user_query']}]})

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"final_report": "Error: GEMINI_API_KEY not found in environment."}
        
    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=messages
        )
        new_history = messages + [{"role": "model", "parts": [{"text": response.text}]}]
        return {"final_report": response.text, "chat_history": new_history}
    except Exception as e:
        return {"final_report": f"LLM Generation Error: {e}"}

# Build the Graph
workflow = StateGraph(AgentState)

workflow.add_node("start", start_node)
workflow.add_node("dispatch_search", lambda state: {})
workflow.add_node("slack", node_slack)
workflow.add_node("wiki", node_wiki)
workflow.add_node("confluence", node_confluence)
workflow.add_node("gdrive", node_gdrive)
workflow.add_node("aggregator", node_aggregator)

workflow.set_entry_point("start")

def should_search(state: AgentState):
    if state.get("get_fresh_context", False):
        return "search"
    return "skip" if state.get("chat_history") else "search"

workflow.add_conditional_edges("start", should_search, {"search": "dispatch_search", "skip": "aggregator"})

# Fan out
workflow.add_edge("dispatch_search", "slack")
workflow.add_edge("dispatch_search", "wiki")
workflow.add_edge("dispatch_search", "confluence")
workflow.add_edge("dispatch_search", "gdrive")

# Fan in
workflow.add_edge("slack", "aggregator")
workflow.add_edge("wiki", "aggregator")
workflow.add_edge("confluence", "aggregator")
workflow.add_edge("gdrive", "aggregator")

workflow.add_edge("aggregator", END)

app = workflow.compile(checkpointer=MemorySaver())

def run_search_loop():
    import uuid
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    print("Welcome to the CalSol Search Agent. Type 'exit' to quit.")
    while True:
        try:
            q = input("\nEnter engineering query: ")
            if q.lower() in ['exit', 'quit']:
                break
            if not q.strip():
                continue
                
            inputs = {"user_query": q}
            # Invoke runs the graph
            result = app.invoke(inputs, config=config)
            print("\n" + result.get('final_report', "No report generated."))
        except KeyboardInterrupt:
            break

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    run_search_loop()
