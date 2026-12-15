
import uuid
import streamlit as st

from streamlit_flow import streamlit_flow
from streamlit_flow.elements import (
    StreamlitFlowNode,
    StreamlitFlowEdge
)
from streamlit_flow.state import StreamlitFlowState

from src.pipeline import RAGPipeline


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Religion & Ecology AI Topography",
    layout="wide"
)

st.title("Religion & Ecology AI Topography \n (RLGN 206 Final Project)")
st.caption(
    "Connect ideas, explore relationships, and discover insights on how concepts tied to nature are related."
)


# --------------------------------------------------
# 2. Initialize session state
# --------------------------------------------------

if "flow_state" not in st.session_state:

    st.session_state.flow_state = StreamlitFlowState(
        nodes=[],
        edges=[]
    )

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = {}

if "rag" not in st.session_state:

    st.session_state.rag = RAGPipeline()
    with st.spinner("Ingesting TXT documents from the documents folder..."):
        st.session_state.rag.ingest()

# --------------------------------------------------
# 3. Sidebar: Add cards and manage knowledge base
# --------------------------------------------------

with st.sidebar:

    st.header("Add a Topic Card")

    with st.form("add_card_form", clear_on_submit=True):

        card_text = st.text_area(
            "Card content",
            placeholder="Enter a concept, term, or idea...",
            height=120
        )

        add_card = st.form_submit_button(
            "➕ Add card",
            use_container_width=True
        )

        if add_card:

            if card_text.strip():

                node_id = f"card_{uuid.uuid4().hex[:8]}"

                card_number = len(
                    st.session_state.flow_state.nodes
                )

                x = (card_number % 3) * 300
                y = (card_number // 3) * 200

                new_node = StreamlitFlowNode(
                    id=node_id,
                    pos=(x, y),
                    data={"content": card_text.strip()},
                    node_type="default",
                    source_position="right",
                    target_position="left",
                    draggable=True,
                    connectable=True,
                    deletable=True,
                    selectable=True,
                    style={
                        "backgroundColor": "#309467",
                        "color": "white",
                        "border": "1px solid #5B9BD5",
                        "borderRadius": "12px",
                        "padding": "12px",
                        "width": "220px"
                    }
                )

                st.session_state.flow_state.nodes.append(
                    new_node
                )
                st.session_state.flow_state.timestamp += 1

                st.session_state.analysis = None

                st.rerun()

            else:
                st.warning("Please enter some text.")

# --------------------------------------------------
# 4. Render the Topography
# --------------------------------------------------

st.subheader("Your Topography")

st.caption(
    "Drag cards to reposition them. Connect two cards "
    "by dragging from one card's connection handle to another."
)

st.session_state.flow_state = streamlit_flow(
    "knowledge_topography",
    st.session_state.flow_state,
    height=600,
    fit_view=True,
    show_controls=True,
    show_minimap=True,
    allow_new_edges=True,
    get_node_on_click=True,
    get_edge_on_click=True,
    enable_pane_menu=True,
    enable_node_menu=True,
    enable_edge_menu=True,
    hide_watermark=True
)


# --------------------------------------------------
# 5. Build a list of available connections
# --------------------------------------------------

nodes = st.session_state.flow_state.nodes
edges = st.session_state.flow_state.edges

node_lookup = {
    node.id: node
    for node in nodes
}

connections = []

for edge in edges:

    source_node = node_lookup.get(edge.source)
    target_node = node_lookup.get(edge.target)

    if source_node and target_node:

        source_text = source_node.data.get(
            "content", edge.source
        )

        target_text = target_node.data.get(
            "content", edge.target
        )

        connections.append({
            "id": edge.id,
            "source": source_text,
            "target": target_text,
            "source_id": edge.source,
            "target_id": edge.target
        })


# --------------------------------------------------
# 6. Analyze a connection using RAG
# --------------------------------------------------
def run_analysis(label, source, target):
    rag = st.session_state.rag
    if not rag.vectorstore.documents:
        st.session_state.analysis_error = "Your knowledge base is empty. Ingest TXT documents first."
        return

    
    query = f"""
                Investigate how the following concepts tied to nature are related.

                CONCEPT A:
                {source}

                CONCEPT B:
                {target}

                Instructions:

                1. First, examine the retrieved documents for relevant information.
                2. Identify any direct or indirect relationships they establish.
                3. If the documents do not explain the relationship,
                use your own pretrained knowledge.
                4. Explain relevant intermediate concepts and mechanisms, but don't cite sources.
                5. Be specific and provide examples for connecting the two concepts, if possible.
                6. Do not refuse to answer merely because the documents
                do not contain information about these concepts.

                Answer the question in 5 sentences and directly without repeating the question.
                """


    try:
        result = rag.ask(query)
        
        edge_id = selected_connection["id"]

        # Save the result for this connection
        st.session_state.analysis_history[edge_id] = {
            "connection": selected_label,
            "source": source,
            "target": target,
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_documents": result["retrieved_documents"]
}
        st.session_state.analysis_error = None
    except Exception as e:
        st.session_state.analysis = None
        st.session_state.analysis_error = f"AI analysis failed: {e}"

st.divider()

st.subheader("🔍 Explore a Connection")

if not connections:

    st.info(
        "Connect two cards on the topography to investigate "
        "their relationship with AI."
    )

else:

    connection_options = {
        f"{c['source'][:45]}  ↔  {c['target'][:45]}": c
        for c in connections
    }

    selected_label = st.selectbox(
        "Select a connection",
        list(connection_options.keys())
    )

    selected_connection = connection_options[selected_label]

    st.button(
        "✨ Find connection with AI",
        type="primary",
        on_click=run_analysis,
        args=(selected_label, selected_connection["source"], selected_connection["target"]),
    )

    if st.session_state.get("analysis_error"):
        st.error(st.session_state.analysis_error)

# --------------------------------------------------
# 7. Display AI output
# --------------------------------------------------

st.divider()

st.subheader("🧠 AI Analysis")

if connections:

    selected_edge_id = selected_connection["id"]

    if selected_edge_id in st.session_state.analysis_history:

        analysis = st.session_state.analysis_history[
            selected_edge_id
        ]

        st.markdown(
            f"### {analysis['source']} ↔ {analysis['target']}"
        )

        st.markdown(analysis["answer"])

        with st.expander("View retrieved sources"):

            for source in analysis["sources"]:

                st.markdown(
                    f"**[{source['source_id']}] "
                    f"{source['source']}**"
                )

                st.caption(f"Chunk: {source['chunk']}")

                st.write(source["text"])

                st.divider()

    else:

        st.info(
            "No analysis has been generated for this connection yet."
        )

else:

    st.info("Create a connection to begin exploring relationships.")

# --------------------------------------------------
# 8. Analysis history
# --------------------------------------------------

st.divider()

st.subheader("📚 Analysis History")

if st.session_state.analysis_history:

    for edge_id, analysis in st.session_state.analysis_history.items():

        with st.expander(
            f"{analysis['source']} ↔ {analysis['target']}"
        ):

            st.markdown(analysis["answer"])

            st.caption("Retrieved sources:")

            for source in analysis["sources"]:

                st.write(
                    f"- [{source['source_id']}] "
                    f"{source['source']}"
                )

else:

    st.write("No previous analyses.")