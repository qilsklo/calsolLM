import streamlit as st
import uuid
import os
from dotenv import load_dotenv

# We need to import the compiled graph application
from search_graph import app as graph_app

# Load environment variables if running locally
load_dotenv()

# Streamlit Cloud Secret handling for GCP service account
if "gcp_service_account" in st.secrets:
    # Write the secret dictionary to a json file so google API client can pick it up
    import json
    with open("service_account.json", "w") as f:
        json.dump(dict(st.secrets["gcp_service_account"]), f)
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "service_account.json"
elif "GOOGLE_APPLICATION_CREDENTIALS" in st.secrets:
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = st.secrets["GOOGLE_APPLICATION_CREDENTIALS"]

# Copy other Streamlit secrets to environment variables if not already set
for key in ["GEMINI_API_KEY", "CONF_AT", "SLACK_USER_TOKEN"]:
    if key in st.secrets and key not in os.environ:
        os.environ[key] = st.secrets[key]

# Set page config
st.set_page_config(page_title="CalSol Search Agent", page_icon="🏎️", layout="wide")

# CSS for a gorgeous dark mode/modern look
custom_css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Elegant header */
.header-container {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    padding: 2rem;
    border-radius: 16px;
    border: 1px solid #334155;
    margin-bottom: 2rem;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
    backdrop-filter: blur(5px);
}

.header-title {
    color: #ffffff;
    font-size: 2.5rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
    background: linear-gradient(90deg, #38bdf8, #3b82f6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.header-subtitle {
    color: #94a3b8;
    font-size: 1.1rem;
    font-weight: 400;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #0b0f19 !important;
    border-right: 1px solid #1e293b !important;
}

/* Sidebar sections */
.sidebar-header {
    font-size: 1.2rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 1rem;
    border-bottom: 1px solid #1e293b;
    padding-bottom: 0.5rem;
}

.source-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.5rem 0.8rem;
    background-color: #111827;
    border: 1px solid #1f2937;
    border-radius: 8px;
    margin-bottom: 0.5rem;
}

.source-name {
    font-size: 0.9rem;
    font-weight: 500;
    color: #e5e7eb;
}

.badge {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
}

.badge-online {
    background-color: #10b981;
    box-shadow: 0 0 10px #10b981;
}

/* Chat styling tweaks */
.stChatMessage {
    border-radius: 12px !important;
    padding: 1.2rem !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1) !important;
    border: 1px solid #1e293b !important;
    background-color: #0f172a !important;
    margin-bottom: 1.2rem !important;
}

[data-testid="stChatMessageUser"] {
    background-color: #1e293b !important;
    border: 1px solid #3b82f6 !important;
}

.mode-badge {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 12px;
    display: inline-block;
    margin-top: 0.5rem;
}

.mode-deep {
    background-color: rgba(59, 130, 246, 0.15);
    color: #60a5fa;
    border: 1px solid rgba(59, 130, 246, 0.3);
}

.mode-fast {
    background-color: rgba(16, 185, 129, 0.15);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.3);
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Main Title and Subtitle Container
st.markdown(
    '''
    <div class="header-container">
        <div class="header-title">CalSol Search Agent 🏎️</div>
        <div class="header-subtitle">High-fidelity RAG engine searching Slack, Confluence, Wiki, and Google Drive.</div>
    </div>
    ''',
    unsafe_allow_html=True
)

# Sidebar Settings & Diagnostics
with st.sidebar:
    st.markdown('<div class="sidebar-header">⚙️ System Control</div>', unsafe_allow_html=True)
    
    get_fresh_context = st.toggle(
        "Get fresh context on every follow-up",
        value=False,
        help="When enabled, the agent queries the data sources (Slack, Confluence, Wiki, Drive) on follow-up questions instead of reusing previous search results. This increases response accuracy at the cost of latency."
    )
    
    st.markdown("---")
    
    if get_fresh_context:
        st.markdown(
            '''
            <div style="background-color: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); padding: 1rem; border-radius: 10px;">
                <span style="color: #60a5fa; font-weight: 700; font-size: 0.95rem;">🔍 Deep Search Active</span>
                <p style="color: #94a3b8; font-size: 0.85rem; margin-top: 0.5rem; margin-bottom: 0;">The agent will scrape live records on every turn. Best for detailed, evolving inquiries. (Higher Latency)</p>
            </div>
            ''',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '''
            <div style="background-color: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); padding: 1rem; border-radius: 10px;">
                <span style="color: #34d399; font-weight: 700; font-size: 0.95rem;">⚡ Fast Chat Active</span>
                <p style="color: #94a3b8; font-size: 0.85rem; margin-top: 0.5rem; margin-bottom: 0;">Initial search results are retained. Subsequent responses leverage the prompt history for rapid-fire Q&A. (Minimum Latency)</p>
            </div>
            ''',
            unsafe_allow_html=True
        )
        
    st.markdown("---")
    st.markdown('<div class="sidebar-header">🏎️ Source Integrations</div>', unsafe_allow_html=True)
    
    sources = [
        ("Confluence DB", "badge-online"),
        ("Wiki DB", "badge-online"),
        ("Google Drive JIT", "badge-online"),
        ("Slack Workspace", "badge-online")
    ]
    
    for name, status_class in sources:
        st.markdown(
            f'''
            <div class="source-item">
                <span class="source-name">{name}</span>
                <span class="badge {status_class}"></span>
            </div>
            ''',
            unsafe_allow_html=True
        )
        
    st.markdown("---")
    st.markdown('<div class="sidebar-header">📄 Retrieved Context</div>', unsafe_allow_html=True)
    
    import html
    
    if "last_context" not in st.session_state or not st.session_state.last_context:
        st.markdown(
            '''
            <div style="background-color: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); padding: 0.8rem; border-radius: 10px; text-align: center;">
                <span style="color: #64748b; font-size: 0.8rem;">No context retrieved yet. Submit a query to inspect live context.</span>
            </div>
            ''',
            unsafe_allow_html=True
        )
    else:
        ctx = st.session_state.last_context
        context_items = [
            ("💬 Slack", ctx.get("slack", "No results")),
            ("📚 Wiki", ctx.get("wiki", "No results")),
            ("🏢 Confluence", ctx.get("confluence", "No results")),
            ("📁 Google Drive JIT", ctx.get("gdrive", "No results"))
        ]
        
        for title, text in context_items:
            escaped_text = html.escape(text) if text else "No results"
            st.markdown(
                f'''
                <div style="margin-bottom: 0.8rem;">
                    <div style="font-size: 0.8rem; font-weight: 700; color: #94a3b8; margin-bottom: 0.25rem;">{title}</div>
                    <div style="max-height: 180px; overflow-y: auto; background-color: #050811; border: 1px solid #1e293b; border-radius: 8px; padding: 0.6rem; font-family: monospace; font-size: 0.75rem; color: #cbd5e1; white-space: pre-wrap; line-height: 1.2;">{escaped_text}</div>
                </div>
                ''',
                unsafe_allow_html=True
            )

# Initialize thread_id for LangGraph checkpointer and messages for Streamlit UI
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "mode" in message:
            if message["mode"] == "deep":
                st.markdown('<div class="mode-badge mode-deep">🔍 Synthesized with fresh retrieved context</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="mode-badge mode-fast">⚡ Synthesized with cached context</div>', unsafe_allow_html=True)

# LangGraph config
config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Chat input
if prompt := st.chat_input("Enter engineering query..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Call LangGraph
    with st.spinner("Searching and synthesizing..."):
        try:
            inputs = {
                "user_query": prompt,
                "get_fresh_context": get_fresh_context
            }
            result = graph_app.invoke(inputs, config=config)
            
            final_report = result.get('final_report', "No report generated.")
            
            # Store retrieved context in session state
            st.session_state.last_context = {
                "slack": result.get('slack_results', 'No results'),
                "wiki": result.get('wiki_results', 'No results'),
                "confluence": result.get('confluence_results', 'No results'),
                "gdrive": result.get('gdrive_results', 'No results')
            }
            
            # First turn always searches, subsequent depend on setting
            is_deep = (len(st.session_state.messages) <= 1) or get_fresh_context
            mode = "deep" if is_deep else "fast"
            
            # Display assistant message
            with st.chat_message("assistant"):
                st.markdown(final_report)
                if mode == "deep":
                    st.markdown('<div class="mode-badge mode-deep">🔍 Synthesized with fresh retrieved context</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="mode-badge mode-fast">⚡ Synthesized with cached context</div>', unsafe_allow_html=True)
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": final_report,
                "mode": mode
            })
        except Exception as e:
            st.error(f"Error during search: {e}")
