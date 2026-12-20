import streamlit as st

from app import process_pdf, ask_question


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.html("""
<style>

.stApp {
    background: #f7f8fc;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}


/* =========================
   HERO
========================= */

.hero {
    background: linear-gradient(
        135deg,
        #111827,
        #1f2937
    );

    padding: 32px 36px;
    border-radius: 22px;
    margin-bottom: 24px;

    box-shadow:
        0 12px 35px rgba(0,0,0,0.10);
}

.hero-title {
    color: #ffffff;
    font-size: 34px;
    font-weight: 800;
    margin: 0;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: 16px;
    margin-top: 10px;
}


/* =========================
   WELCOME CARD
========================= */

.welcome-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 18px;

    padding: 25px;

    margin-top: 18px;

    box-shadow:
        0 6px 25px rgba(0,0,0,0.05);
}

.welcome-title {
    color: #111827;
    font-size: 22px;
    font-weight: 750;
    margin-bottom: 8px;
}

.welcome-description {
    color: #64748b;
    font-size: 15px;
    line-height: 1.6;
}


/* =========================
   FEATURE CARDS
========================= */

.features {
    display: grid;
    grid-template-columns:
        repeat(3, 1fr);

    gap: 14px;
    margin-top: 20px;
}

.feature {
    background: #f8fafc;

    border: 1px solid #e2e8f0;

    border-radius: 14px;

    padding: 17px;

    min-height: 105px;
}

.feature-icon {
    font-size: 25px;
    margin-bottom: 7px;
}

.feature-title {
    color: #111827;
    font-weight: 700;
    font-size: 15px;
}

.feature-description {
    color: #64748b;
    font-size: 12px;
    margin-top: 4px;
}


/* =========================
   STATUS
========================= */

.status {
    display: flex;
    align-items: center;

    gap: 9px;

    padding: 13px 16px;

    border-radius: 12px;

    background: #f0fdf4;

    color: #166534;

    border: 1px solid #bbf7d0;

    font-size: 14px;

    font-weight: 600;

    margin-bottom: 18px;
}


/* =========================
   SIDEBAR
========================= */

section[data-testid="stSidebar"] {
    background: #111827;
}

section[data-testid="stSidebar"] * {
    color: white;
}


/* =========================
   BUTTONS
========================= */

.stButton > button {
    border-radius: 11px;
    font-weight: 650;
    min-height: 42px;
}


/* =========================
   CHAT
========================= */

.stChatMessage {
    border-radius: 16px;
}


/* =========================
   FOOTER
========================= */

.app-footer {
    text-align: center;

    color: #94a3b8;

    font-size: 12px;

    margin-top: 40px;

    padding-top: 20px;

    border-top: 1px solid #e5e7eb;
}


/* =========================
   MOBILE
========================= */

@media (max-width: 700px) {

    .features {
        grid-template-columns: 1fr;
    }

    .hero-title {
        font-size: 27px;
    }

}

</style>
""")


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

if "pdf_info" not in st.session_state:
    st.session_state.pdf_info = None


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.html("""
    <div style="
        font-size:27px;
        font-weight:800;
        margin-bottom:4px;
    ">
        📚 RAG AI
    </div>

    <div style="
        color:#94a3b8;
        font-size:14px;
        margin-bottom:28px;
    ">
        Your private PDF assistant
    </div>
    """)


    # -----------------------------------------------------
    # DOCUMENT
    # -----------------------------------------------------

    st.markdown("### 📄 Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Upload a normal or scanned PDF."
    )


    # -----------------------------------------------------
    # PROCESS PDF
    # -----------------------------------------------------

    if uploaded_file:

        if st.session_state.pdf_name != uploaded_file.name:

            with st.spinner("Reading your PDF..."):

                pdf_bytes = uploaded_file.getvalue()

                result = process_pdf(pdf_bytes)


            if result["success"]:

                st.session_state.pdf_loaded = True

                st.session_state.pdf_name = uploaded_file.name

                st.session_state.pdf_info = {
                    "characters": len(result["text"]),
                    "chunks": len(result["chunks"])
                }

                st.session_state.messages = []

                st.success("PDF ready!")

            else:

                st.session_state.pdf_loaded = False

                st.error(result["message"])


    # -----------------------------------------------------
    # DOCUMENT INFO
    # -----------------------------------------------------

    if st.session_state.pdf_loaded:

        st.markdown("---")

        st.markdown("### 📊 Document")

        st.html(f"""
        <div style="
            background:#1f2937;
            border:1px solid #374151;
            padding:14px;
            border-radius:12px;
            margin-bottom:12px;
        ">

            <div style="
                font-weight:700;
                word-break:break-word;
            ">
                📄 {st.session_state.pdf_name}
            </div>

        </div>
        """)

        info = st.session_state.pdf_info

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Characters",
                info["characters"]
            )

        with col2:

            st.metric(
                "Chunks",
                info["chunks"]
            )


    # -----------------------------------------------------
    # CLEAR CONVERSATION
    # -----------------------------------------------------

    st.markdown("---")

    if st.button(
        "🗑️ Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


    # -----------------------------------------------------
    # SIDEBAR FOOTER
    # -----------------------------------------------------

    st.html("""
    <div style="
        position:fixed;
        bottom:18px;
        color:#64748b;
        font-size:12px;
    ">
        🔒 Local AI • Ollama + Qwen3
    </div>
    """)


# =========================================================
# HERO HEADER
# =========================================================

st.html("""
<div class="hero">

    <div class="hero-title">
        📚 RAG AI Assistant
    </div>

    <div class="hero-subtitle">
        Upload a PDF and ask questions using
        AI-powered document search.
    </div>

</div>
""")


# =========================================================
# DOCUMENT STATUS
# =========================================================

if st.session_state.pdf_loaded:

    st.html(f"""
    <div class="status">

        🟢

        <span>
            {st.session_state.pdf_name}
            is ready for questions
        </span>

    </div>
    """)

else:

    st.info(
        "👈 Upload a PDF from the sidebar to get started."
    )


# =========================================================
# WELCOME SCREEN
# =========================================================

if not st.session_state.messages:

    st.html("""
    <div class="welcome-card">

        <div class="welcome-title">
            👋 Welcome!
        </div>

        <div class="welcome-description">
            I can answer questions from your PDF.
            Upload your document and start asking.
        </div>


        <div class="features">


            <div class="feature">

                <div class="feature-icon">
                    📄
                </div>

                <div class="feature-title">
                    Upload
                </div>

                <div class="feature-description">
                    Normal or scanned PDFs
                </div>

            </div>


            <div class="feature">

                <div class="feature-icon">
                    🔎
                </div>

                <div class="feature-title">
                    Search
                </div>

                <div class="feature-description">
                    Find relevant information
                </div>

            </div>


            <div class="feature">

                <div class="feature-icon">
                    🤖
                </div>

                <div class="feature-title">
                    Ask
                </div>

                <div class="feature-description">
                    Get answers from your PDF
                </div>

            </div>


        </div>

    </div>
    """)


# =========================================================
# CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    if message["role"] == "user":

        with st.chat_message("user"):

            st.markdown(message["content"])

    else:

        st.html(f"""
        <div style="
            background:#ffffff;
            color:#1f2937;
            padding:20px;
            border-radius:18px;
            border:1px solid #e5e7eb;
            margin:12px 0 20px 0;
            box-shadow:0 4px 15px rgba(0,0,0,0.05);
            font-size:15px;
            line-height:1.7;
        ">

            <div style="
                color:#475569;
                font-size:12px;
                font-weight:700;
                margin-bottom:8px;
            ">
                🤖 AI ASSISTANT
            </div>

            <div style="color:#1f2937;">
                {message["content"]}
            </div>

        </div>
        """)

# =========================================================
# QUESTION INPUT
# =========================================================

if st.session_state.pdf_loaded:

    question = st.chat_input(
        "Ask anything about your PDF..."
    )

    if question:

        # ---------------------------------------------
        # USER MESSAGE
        # ---------------------------------------------

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )


        with st.chat_message("user"):

            st.markdown(question)


        # ---------------------------------------------
        # AI ANSWER
        # ---------------------------------------------

    with st.spinner("Searching your PDF..."):

        try:

            result = ask_question(question)

            answer = result["answer"]
            context = result["context"]

            # Save answer
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

            # Display answer
            st.html(f"""
            <div style="
                background:#ffffff;
                color:#1f2937;
                padding:20px;
                border-radius:18px;
                border:1px solid #e5e7eb;
                margin:12px 0 20px 0;
                box-shadow:0 4px 15px rgba(0,0,0,0.05);
                font-size:15px;
                line-height:1.7;
            ">

                <div style="
                    color:#475569;
                    font-size:12px;
                    font-weight:700;
                    margin-bottom:8px;
                ">
                    🤖 AI ASSISTANT
                </div>

                <div style="
                    color:#1f2937;
                ">
                    {answer}
                </div>

            </div>
            """)

            with st.expander(
                "🔎 View retrieved PDF information"
            ):
                st.write(context)

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )

else:

    st.chat_input(
        "Upload a PDF first...",
        disabled=True
    )


# =========================================================
# FOOTER
# =========================================================

st.html("""
<div class="app-footer">
    Built with Streamlit • LangChain • ChromaDB •
    Ollama • Qwen3
</div>
""")