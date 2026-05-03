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

st.set_page_config(page_title="CalSol Search Agent", page_icon="🏎️", layout="centered")

st.title("CalSol RAG Search Agent 🏎️")
st.markdown("Search across Slack, Confluence, Wiki, and Google Drive.")

# Initialize thread_id for LangGraph checkpointer and messages for Streamlit UI
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# LangGraph config
config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Chat input
if prompt := st.chat_input("Enter engineering query:"):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Call LangGraph
    with st.spinner("Searching and synthesizing..."):
        try:
            inputs = {"user_query": prompt}
            result = graph_app.invoke(inputs, config=config)
            
            final_report = result.get('final_report', "No report generated.")
            
            # Display assistant message
            with st.chat_message("assistant"):
                st.markdown(final_report)
            
            st.session_state.messages.append({"role": "assistant", "content": final_report})
        except Exception as e:
            st.error(f"Error during search: {e}")
