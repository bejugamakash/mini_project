# mindmap.py

import streamlit as st
from pyvis.network import Network
from streamlit.components.v1 import html
import tempfile
import os
import textwrap
from agent_graph import load_pdf_text, summary_tool  # Using directly from agent_graph


# --------- Auto-wrap function ---------
def auto_wrap_label(text, width=20):
    """Wraps text to a given character width for PyVis display."""
    if not text:
        return ""
    return "<br>".join(textwrap.wrap(text, width))


# Function to generate topics/subtopics from text
def extract_topics(text):
    summarizer = summary_tool()  # Already returns RunnableLambda
    response = summarizer.invoke({"input": text})
    # Clean and structure response into mindmap points
    lines = response.strip().split("\n")
    topics = {}
    current_topic = None

    for line in lines:
        line = line.strip("-• ").strip()
        if not line:
            continue
        if ":" in line:
            topic, sub = line.split(":", 1)
            current_topic = topic.strip()
            topics[current_topic] = [sub.strip()]
        elif current_topic:
            topics[current_topic].append(line)
        else:
            topics[line] = []

    return topics


# --------- Build Mindmap with clickable nodes ---------
def build_mindmap(topic, topics_dict):
    net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="black", directed=True)

    # Force hierarchical layout
    net.set_options("""
    {
      "layout": {
        "hierarchical": {
          "enabled": true,
          "direction": "LR",
          "sortMethod": "hubsize",
          "levelSeparation": 200,
          "nodeSpacing": 200
        }
      },
      "nodes": {
        "font": { "size": 18, "color": "black" }
      },
      "interaction": {
        "zoomView": true,
        "dragView": true,
        "selectConnectedEdges": true
      },
      "physics": {
        "enabled": false
      }
    }
    """)

    def wrap_label(text, width=20):
        return "<br>".join(textwrap.wrap(text, width))

    # Add root node
    net.add_node(topic, label=wrap_label(topic), shape="box", color="#ff9999", level=0)

    for subtopic, details in topics_dict.items():
        net.add_node(subtopic, label=wrap_label(subtopic), shape="ellipse", color="#99ccff", level=1, title=subtopic)
        net.add_edge(topic, subtopic)

        if isinstance(details, list):
            for item in details:
                net.add_node(item, label=wrap_label(item), shape="dot", color="#ccffcc", level=2, title=item)
                net.add_edge(subtopic, item)

    # Add JavaScript for node click event
    click_js = """
    <script type="text/javascript">
    document.addEventListener("DOMContentLoaded", function() {
        var nodes = window.network.body.nodes;
        window.network.on("selectNode", function(params) {
            if(params.nodes.length > 0) {
                var nodeId = params.nodes[0];
                var nodeLabel = nodes[nodeId].options.label.replace(/<br>/g, " ");
                window.parent.postMessage(
                    { clicked_node: nodeLabel },
                    "*"
                );
            }
        });
    });
    </script>
    """
    net.html += click_js

    return net


# Function to display pyvis network in Streamlit
def display_network(net):
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    net.save_graph(tmp_file.name)
    with open(tmp_file.name, 'r', encoding='utf-8') as f:
        html_code = f.read()
    html(html_code, height=750)
    os.unlink(tmp_file.name)


# ---------------- Streamlit UI ---------------- #
def mindmap_ui():
    st.markdown(
        """
        <style>
            body, .stApp {
                background-color: black !important;
                color: white !important;
            }
            .stRadio > div { color: white; }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.title("🧠 Mind Mapping - StudyNest")
    st.markdown("Visualize your knowledge with mind maps. Upload a PDF or enter a topic to get started.")

    option = st.radio("Choose Input Type", ["Upload PDF", "Enter Topic"])

    if option == "Upload PDF":
        pdf_file = st.file_uploader("Upload your study PDF", type=["pdf"])
        if pdf_file is not None:
            with st.spinner("Extracting topics and generating mind map..."):
                text = load_pdf_text(pdf_file)
                topics_dict = extract_topics(text)
                net = build_mindmap("PDF Topics", topics_dict)
                display_network(net)

    elif option == "Enter Topic":
        user_topic = st.text_input("Enter a study topic")
        if user_topic:
            with st.spinner("Generating mind map..."):
                topics_dict = extract_topics(user_topic)
                net = build_mindmap(user_topic.title(), topics_dict)
                display_network(net)
