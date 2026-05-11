"""
Local Ollama ChatGPT-like Desktop Application
PySide6 (Qt6) desktop chat interface
"""

import sys
import json
import uuid
import re
from datetime import datetime
from pathlib import Path
import markdown


from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QPushButton, QListWidget, QListWidgetItem, QComboBox,
    QLabel, QSplitter, QFrame, QMessageBox, QSizePolicy, QAbstractItemView,
    QMenu, QDialog, QInputDialog, QStatusBar, QProgressBar, QSystemTrayIcon,
    QScrollArea
)
from PySide6.QtCore import Qt, QThread, Signal, QSize, QTimer, QEvent
from PySide6.QtGui import QFont, QColor, QIcon, QKeySequence, QTextDocument

from ollama import chat, list as list_models

from rag_engine import RAGEngine


# Theme configuration
CURRENT_THEME = "dark"  # Can be "light" or "dark"

# RAG Configuration
RAG_ENABLED = True

# Initialize the RAG engine (uses Ollama embeddings + ChromaDB)
rag_engine = RAGEngine()


def sanitize_model_output(text: str) -> str:
    """Clean up garbled SentencePiece tokenizer artifacts from model output.
    
    Some finetuned models output raw SentencePiece space markers (U+2581 ▁)
    and other byte-level artifacts instead of proper text.
    """
    # Replace SentencePiece space marker ▁ (U+2581) with a regular space
    text = text.replace('\u2581', ' ')
    # Remove raw byte representations that some models emit
    # Pattern: [UNK_BYTE_0x...] or similar unknown token markers
    text = re.sub(r'\[UNK_BYTE_[^\]]*\]', '', text)
    # Remove garbled multi-byte sequences (common in broken tokenizers)
    # These are the Γûü / Γáç type artifacts from CP437/Latin encoding of UTF-8 bytes
    text = re.sub(r'[\u0080-\u00ff]{2,4}', '', text)
    # Clean up excessive whitespace left behind
    text = re.sub(r'  +', ' ', text)
    text = re.sub(r'\n ', '\n', text)
    return text.strip()


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------
CONVERSATIONS_FILE = Path(__file__).parent / "conversations.json"
conversations: dict = {}


def load_conversations():
    global conversations
    if CONVERSATIONS_FILE.exists():
        with open(CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            conversations = json.load(f)
    else:
        conversations = {}


def save_conversations():
    with open(CONVERSATIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(conversations, f, indent=2, ensure_ascii=False)


# Only show these chat-capable models in the UI
ALLOWED_MODELS = {"mistral", "llama3.2", "gemma3"}

def get_available_models() -> list[str]:
    try:
        response = list_models()
        models = response.get("models", [])
        names = [m["name"] for m in models]
        # Only keep allowed chat models
        filtered = [n for n in names if any(n.startswith(a) for a in ALLOWED_MODELS)]
        return filtered if filtered else ["mistral"]
    except Exception as e:
        print(f"Error getting models: {e}")
        return ["mistral"]



# ---------------------------------------------------------------------------
# Background worker for streaming Ollama responses
# ---------------------------------------------------------------------------
class ChatWorker(QThread):
    """Streams the Ollama response in a background thread."""
    chunk_received = Signal(str)   # partial text chunk
    finished = Signal(str)         # full response text
    error_occurred = Signal(str)   # error message

    def __init__(self, model: str, messages: list, use_rag: bool = False):
        super().__init__()
        self.model = model
        self.messages = messages
        self.use_rag = use_rag
        self._stop_requested = False
        self.rag_sources = []  # Track which sources were used

    def request_stop(self):
        """Request the worker to stop streaming."""
        self._stop_requested = True

    def run(self):
        full_response = ""
        try:
            # Prepare messages with RAG context if enabled
            api_messages = self.messages.copy()
            
            if self.use_rag and rag_engine.store.count() > 0:
                # Get the user's last message for retrieval
                user_query = ""
                for msg in reversed(self.messages):
                    if msg["role"] == "user":
                        user_query = msg["content"]
                        break
                
                if user_query:
                    # Retrieve relevant context from vector DB
                    context, sources = rag_engine.retrieve_with_sources(user_query, top_k=5)
                    self.rag_sources = sources
                    
                    if context:
                        rag_system_prompt = f"""You are ESTechs' official AI assistant. Answer questions using ONLY the context below.

<CONTEXT>
{context}
</CONTEXT>

RULES:
1. Answer ONLY from the context above. Do not guess or invent information.
2. When listing items, use bullet points and include available details (specs, descriptions).
3. If the context does not contain the answer, say: "I don't have enough information to answer that. Please check https://estechs.com/ for details."
4. Be concise and professional. Cite the page or section when possible."""
                        
                        api_messages.insert(0, {
                            "role": "system",
                            "content": rag_system_prompt
                        })
            else:
                # Use a system prompt for general questions (non-RAG mode)
                general_system_prompt = """You are a helpful, accurate, and professional AI assistant. 

GUIDELINES:
1. Be clear and concise in your responses
2. Provide accurate information - if unsure, say so
3. Structure complex answers with bullet points or numbered lists
4. Be professional and friendly in tone
5. If asking for clarification would help, ask follow-up questions
6. Correct misconceptions politely
7. Admit when you don't have enough information"""
                
                api_messages.insert(0, {
                    "role": "system",
                    "content": general_system_prompt
                })
            
            response = chat(
                model=self.model,
                messages=api_messages,
                stream=True,
            )
            for chunk in response:
                if self._stop_requested:
                    break
                content = ""
                try:
                    if isinstance(chunk, dict):
                        content = chunk.get("message", {}).get("content", "")
                    elif hasattr(chunk, "message"):
                        msg = chunk.message
                        if hasattr(msg, "content"):
                            content = msg.content or ""
                        elif isinstance(msg, dict):
                            content = msg.get("content", "")
                except Exception as ex:
                    print(f"[DEBUG] Chunk parse error: {ex}, chunk type={type(chunk)}, chunk={chunk}")
                if content:
                    full_response += content
                    self.chunk_received.emit(content)

            self.finished.emit(sanitize_model_output(full_response))
        except Exception as e:
            self.error_occurred.emit(str(e))



# ---------------------------------------------------------------------------
# Stylesheets - Light and Dark themes
# ---------------------------------------------------------------------------
def get_stylesheet(theme: str = "dark") -> str:
    """Return stylesheet based on theme."""
    if theme == "light":
        return get_light_stylesheet()
    else:
        return get_dark_stylesheet()


def get_dark_stylesheet() -> str:
    return """
QMainWindow {
    background: #0f172a;
}

/* ---------- Sidebar ---------- */
#sidebar {
    background: #1e293b;
    border-right: 2px solid #334155;
}

#sidebar QLabel {
    color: #e2e8f0;
    font-weight: 700;
    padding: 8px 0;
    font-size: 13px;
    letter-spacing: 0.5px;
}

#sidebar QPushButton#newChatBtn {
    background: #667eea;
    color: white;
    border: 2px solid #5a67d8;
    border-radius: 8px;
    padding: 14px 18px;
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 12px;
}
#sidebar QPushButton#newChatBtn:hover {
    background: #5a67d8;
}
#sidebar QPushButton#newChatBtn:pressed {
    background: #4c51bf;
}

#conversationsList {
    background: #1e293b;
    color: #e2e8f0;
    border: 2px solid #334155;
    font-size: 14px;
    outline: none;
    font-weight: 600;
}

#conversationsList::item {
    padding: 14px 12px;
    border-radius: 8px;
    margin: 5px 6px;
    background: #334155;
    border: 1px solid #475569;
    color: #e2e8f0;
}

#conversationsList::item:hover {
    background: #475569;
}

#conversationsList::item:selected {
    background: #667eea;
    color: white;
    font-weight: 600;
}

/* ---------- Header ---------- */
#headerFrame {
    background: #1e293b;
    border-bottom: 2px solid #334155;
}

#chatTitle {
    font-size: 24px;
    font-weight: 800;
    color: #e2e8f0;
    letter-spacing: -0.5px;
}

#modelSelector {
    padding: 10px 12px;
    border: 2px solid #475569;
    border-radius: 8px;
    font-size: 14px;
    background: #334155;
    color: #e2e8f0;
    font-weight: 600;
}

#modelSelector:hover {
    border-color: #667eea;
}

#modelSelector:focus {
    border-color: #667eea;
}

#modelSelector QAbstractItemView {
    background: #334155;
    color: #e2e8f0;
    selection-background-color: #667eea;
}

/* ---------- Chat display ---------- */
#chatScrollArea {
    background: #0f172a;
    border: 2px solid #334155;
}

#chatContainer {
    background: #0f172a;
}

/* ---------- Input area ---------- */
#inputFrame {
    background: #1e293b;
    border-top: 2px solid #334155;
    padding: 12px;
}

#messageInput {
    border: 2px solid #475569;
    border-radius: 8px;
    font-size: 15px;
    padding: 14px;
    background: #334155;
    color: #e2e8f0;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-weight: 500;
}

#messageInput:hover {
    border-color: #667eea;
}

#messageInput:focus {
    border: 2px solid #667eea;
    background: #2d3748;
}

#sendBtn {
    background: #667eea;
    color: white;
    border: 2px solid #5a67d8;
    border-radius: 8px;
    padding: 14px 28px;
    font-weight: 700;
    font-size: 15px;
    min-width: 90px;
}

#sendBtn:hover {
    background: #5a67d8;
}

#sendBtn:pressed {
    background: #4c51bf;
}

#sendBtn:disabled {
    background: #475569;
    color: #94a3b8;
}

#themeBtn {
    background: #667eea;
    color: white;
    border: 2px solid #5a67d8;
    border-radius: 8px;
    padding: 10px 16px;
    font-weight: 600;
    font-size: 14px;
}

#themeBtn:hover {
    background: #5a67d8;
}

/* ---------- Delete button ---------- */
QPushButton#deleteBtn {
    background: #ef4444;
    color: white;
    border: 2px solid #dc2626;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    font-weight: 600;
}

QPushButton#deleteBtn:hover {
    background: #dc2626;
    border-color: #b91c1c;
}

/* ---------- Stop button ---------- */
QPushButton#stopBtn {
    background: #ef4444;
    color: white;
    border: 2px solid #dc2626;
    border-radius: 8px;
    padding: 10px 14px;
    font-weight: 700;
    font-size: 15px;
}

QPushButton#stopBtn:hover {
    background: #dc2626;
    border-color: #b91c1c;
}

/* ---------- Context menu ---------- */
QMenu {
    background: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 6px;
}

QMenu::item:selected {
    background: #667eea;
}

/* ---------- Dialog boxes ---------- */
QMessageBox {
    background: #1e293b;
}

QMessageBox QLabel {
    color: #e2e8f0;
}

QInputDialog {
    background: #1e293b;
    color: #e2e8f0;
}

/* ---------- Status bar ---------- */
QStatusBar {
    background: #1e293b;
    border-top: 2px solid #334155;
    color: #94a3b8;
}

/* ---------- Scrollbars ---------- */
QScrollBar:vertical {
    background: #1e293b;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #475569;
    border-radius: 5px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #667eea;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


def get_light_stylesheet() -> str:
    return """
QMainWindow {
    background: #ffffff;
}

/* ---------- Sidebar ---------- */
#sidebar {
    background: #f1f5f9;
    border-right: 2px solid #e2e8f0;
}

#sidebar QLabel {
    color: #475569;
    font-weight: 700;
    padding: 8px 0;
    font-size: 13px;
    letter-spacing: 0.5px;
}

#sidebar QPushButton#newChatBtn {
    background: #667eea;
    color: white;
    border: 2px solid #5a67d8;
    border-radius: 8px;
    padding: 14px 18px;
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 12px;
}
#sidebar QPushButton#newChatBtn:hover {
    background: #5a67d8;
}

#conversationsList {
    background: #f1f5f9;
    color: #0f172a;
    border: 2px solid #cbd5e1;
    font-size: 14px;
    outline: none;
    font-weight: 600;
}

#conversationsList::item {
    padding: 14px 12px;
    border-radius: 8px;
    margin: 5px 6px;
    background: #e8edf7;
    border: 1px solid #cbd5e1;
    color: #0f172a;
}

#conversationsList::item:hover {
    background: #dce5f5;
}

#conversationsList::item:selected {
    background: #667eea;
    color: white;
    font-weight: 600;
}

/* ---------- Header ---------- */
#headerFrame {
    background: #fafbfc;
    border-bottom: 1px solid #e2e8f0;
}

#chatTitle {
    font-size: 24px;
    font-weight: 800;
    color: #0f172a;
}

#modelSelector {
    padding: 10px 12px;
    border: 2px solid #cbd5e1;
    border-radius: 8px;
    font-size: 14px;
    background: white;
    font-weight: 600;
    color: #0f172a;
}

#modelSelector:hover {
    border-color: #667eea;
}

/* ---------- Chat display ---------- */
#chatScrollArea {
    background: #fafbfc;
    border: 2px solid #cbd5e1;
}

#chatContainer {
    background: #fafbfc;
}

/* ---------- Input area ---------- */
#inputFrame {
    background: #fafbfc;
    border-top: 1px solid #e2e8f0;
}

#messageInput {
    border: 2px solid #cbd5e1;
    border-radius: 8px;
    font-size: 15px;
    padding: 14px;
    background: white;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-weight: 500;
    color: #0f172a;
}

#messageInput:focus {
    border: 2px solid #667eea;
    background: #f0f9ff;
}

#sendBtn {
    background: #667eea;
    color: white;
    border: 2px solid #5a67d8;
    border-radius: 8px;
    padding: 14px 28px;
    font-weight: 700;
    font-size: 15px;
}

#sendBtn:hover {
    background: #5a67d8;
}

#sendBtn:disabled {
    background: #cbd5e1;
    color: #64748b;
}

#themeBtn {
    background: #667eea;
    color: white;
    border: 2px solid #5a67d8;
    border-radius: 8px;
    padding: 10px 16px;
    font-weight: 600;
    font-size: 14px;
}

#themeBtn:hover {
    background: #5a67d8;
}

/* ---------- Delete button ---------- */
QPushButton#deleteBtn {
    background: #ef4444;
    color: white;
    border: 2px solid #dc2626;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    font-weight: 600;
}

QPushButton#deleteBtn:hover {
    background: #dc2626;
}

/* ---------- Stop button ---------- */
QPushButton#stopBtn {
    background: #ef4444;
    color: white;
    border: 2px solid #dc2626;
    border-radius: 8px;
    padding: 10px 14px;
    font-weight: 700;
    font-size: 15px;
}

QPushButton#stopBtn:hover {
    background: #dc2626;
    border-color: #b91c1c;
}

/* ---------- Status bar ---------- */
QStatusBar {
    background: #fafbfc;
    border-top: 1px solid #e2e8f0;
    color: #475569;
}

QMenu {
    background: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
}

QMenu::item:selected {
    background: #667eea;
    color: white;
}

/* ---------- Scrollbars ---------- */
QScrollBar:vertical {
    background: #f1f5f9;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #cbd5e1;
    border-radius: 5px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #667eea;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


# ---------------------------------------------------------------------------
# RAG Indexing worker (background thread)
# ---------------------------------------------------------------------------
class RAGIndexWorker(QThread):
    """Index a website in the background so UI doesn't freeze."""
    progress = Signal(str)
    finished = Signal()
    
    def __init__(self, url: str, max_pages: int = 999):
        super().__init__()
        self.url = url
        self.max_pages = max_pages
    
    def run(self):
        try:
            self.progress.emit(f"⏳ Scraping {self.url}...")
            rag_engine.index_website(self.url, max_pages=self.max_pages)
            self.progress.emit("✓ Indexing complete!")
        except Exception as e:
            self.progress.emit(f"✗ Error: {e}")
        self.finished.emit()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class OllamaChatWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        global CURRENT_THEME
        self.setWindowTitle("Estek Chat Bot - Local AI")
        self.resize(1200, 750)
        self.setMinimumSize(850, 550)

        self.current_conversation_id: str | None = None
        self.worker: ChatWorker | None = None
        self.current_theme = CURRENT_THEME
        self.rag_enabled = RAG_ENABLED
        
        # Status bar
        self.statusBar().showMessage("Ready")

        self._build_ui()
        self._apply_theme(self.current_theme)

        # Populate data
        self._load_models()
        self._refresh_conversation_list()
        
        # Show welcome dialog if no conversations
        if not conversations:
            self._show_welcome_dialog()
            
    def _apply_theme(self, theme: str):
        """Apply theme and re-render messages."""
        global CURRENT_THEME
        self.current_theme = theme
        CURRENT_THEME = theme
        self.setStyleSheet(get_stylesheet(theme))
        
        # Update theme button text
        self.theme_btn.setText("🌙 Dark" if theme == "light" else "☀️ Light")
        
        # Re-render current conversation
        if self.current_conversation_id and self.current_conversation_id in conversations:
            self._render_messages(conversations[self.current_conversation_id].get("messages", []))
        
        self.statusBar().showMessage(f"Switched to {theme.capitalize()} theme ✓", 2000)

    def _show_welcome_dialog(self):
        """Show a welcome dialog when app starts with no conversations."""
        msg = QMessageBox(self)
        msg.setWindowTitle("Welcome to Ollama Chat with RAG")
        msg.setText("Welcome! Click '+ New Chat' to start your first conversation.")
        msg.setDetailedText(
            "Features:\n"
            "• Chat with local Ollama models\n"
            "• RAG (Retrieval-Augmented Generation) with company context\n"
            "• Persistent conversation history\n"
            "• Real-time streaming responses\n"
            "• Multiple model support\n\n"
            "Toggle RAG on/off using the 🔍 RAG button in the header.\n\n"
            "Make sure Ollama is running before starting!"
        )
        msg.setIcon(QMessageBox.Icon.Information)
        msg.exec()

    # ---- UI construction ---------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter)

        # ---- Sidebar ----
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(300)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(12, 12, 12, 12)

        # Sidebar header
        header_label = QLabel("Conversations")
        header_label.setStyleSheet("color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 1px;")
        sidebar_layout.addWidget(header_label)

        new_chat_btn = QPushButton("+ New Chat")
        new_chat_btn.setObjectName("newChatBtn")
        new_chat_btn.setMinimumHeight(40)
        new_chat_btn.setCursor(Qt.PointingHandCursor)
        new_chat_btn.clicked.connect(self._new_conversation)
        sidebar_layout.addWidget(new_chat_btn)

        self.conv_list = QListWidget()
        self.conv_list.setObjectName("conversationsList")
        self.conv_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.conv_list.currentItemChanged.connect(self._on_conversation_selected)
        self.conv_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.conv_list.customContextMenuRequested.connect(self._show_conv_context_menu)
        self.conv_list.doubleClicked.connect(self._rename_conversation)
        sidebar_layout.addWidget(self.conv_list, 1)

        delete_btn = QPushButton("🗑️ Delete Selected")
        delete_btn.setObjectName("deleteBtn")
        delete_btn.setMinimumHeight(36)
        delete_btn.setCursor(Qt.PointingHandCursor)
        delete_btn.clicked.connect(self._delete_conversation)
        sidebar_layout.addWidget(delete_btn)

        splitter.addWidget(sidebar)

        # ---- Main area ----
        main_area = QWidget()
        main_layout = QVBoxLayout(main_area)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Header
        header = QFrame()
        header.setObjectName("headerFrame")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 14, 20, 14)

        self.chat_title = QLabel("Estek Chat Bot")
        self.chat_title.setObjectName("chatTitle")
        header_layout.addWidget(self.chat_title)
        header_layout.addStretch()

        self.theme_btn = QPushButton("☀️ Light")
        self.theme_btn.setObjectName("themeBtn")
        self.theme_btn.setMinimumHeight(36)
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self._toggle_theme)
        header_layout.addWidget(self.theme_btn)

        self.model_selector = QComboBox()
        self.model_selector.setObjectName("modelSelector")
        self.model_selector.setMinimumWidth(220)
        self.model_selector.setMinimumHeight(36)
        header_layout.addWidget(self.model_selector)

        self.rag_toggle_btn = QPushButton("🔍 RAG: ON")
        self.rag_toggle_btn.setObjectName("themeBtn")
        self.rag_toggle_btn.setMinimumHeight(36)
        self.rag_toggle_btn.setMaximumWidth(140)
        self.rag_toggle_btn.setCursor(Qt.PointingHandCursor)
        self.rag_toggle_btn.clicked.connect(self._toggle_rag)
        header_layout.addWidget(self.rag_toggle_btn)

        # RAG Index button - for adding websites to RAG database
        self.rag_index_btn = QPushButton("📥 Index")
        self.rag_index_btn.setObjectName("themeBtn")
        self.rag_index_btn.setMinimumHeight(36)
        self.rag_index_btn.setMaximumWidth(100)
        self.rag_index_btn.setCursor(Qt.PointingHandCursor)
        self.rag_index_btn.setToolTip("Add a website or file to the RAG knowledge base")
        self.rag_index_btn.clicked.connect(self._show_rag_manager)
        header_layout.addWidget(self.rag_index_btn)

        main_layout.addWidget(header)

        # Chat display (scroll area with bubble widgets)
        self.chat_scroll_area = QScrollArea()
        self.chat_scroll_area.setObjectName("chatScrollArea")
        self.chat_scroll_area.setWidgetResizable(True)
        self.chat_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.chat_container = QWidget()
        self.chat_container.setObjectName("chatContainer")
        self.chat_layout = QVBoxLayout(self.chat_container)
        self.chat_layout.setContentsMargins(16, 16, 16, 16)
        self.chat_layout.setSpacing(8)
        self.chat_layout.addStretch()

        self.chat_scroll_area.setWidget(self.chat_container)
        main_layout.addWidget(self.chat_scroll_area, 1)

        self._streaming_label = None
        self._streaming_container = None

        # Input area
        input_frame = QFrame()
        input_frame.setObjectName("inputFrame")
        input_layout = QHBoxLayout(input_frame)
        input_layout.setContentsMargins(16, 12, 16, 12)
        input_layout.setSpacing(10)

        self.message_input = QTextEdit()
        self.message_input.setObjectName("messageInput")
        self.message_input.setPlaceholderText("Type your message... (Enter to send, Shift+Enter for new line)")
        self.message_input.setMaximumHeight(100)
        self.message_input.setMinimumHeight(44)
        self.message_input.setAcceptRichText(False)
        self.message_input.installEventFilter(self)
        input_layout.addWidget(self.message_input, 1)

        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("sendBtn")
        self.send_btn.setFixedHeight(44)
        self.send_btn.setFixedWidth(90)
        self.send_btn.setCursor(Qt.PointingHandCursor)
        self.send_btn.clicked.connect(self._on_action_btn_clicked)
        input_layout.addWidget(self.send_btn)
        self._is_generating = False

        main_layout.addWidget(input_frame)

        splitter.addWidget(main_area)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    # ---- Event filter for Enter / Shift+Enter in input ---------------------
    def eventFilter(self, obj, event):
        if obj is self.message_input and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & Qt.ShiftModifier):
                self._on_action_btn_clicked()
                return True
        return super().eventFilter(obj, event)

    def _on_action_btn_clicked(self):
        """Route the action button click to send or stop."""
        if self._is_generating:
            self._stop_generation()
        else:
            self._send_message()

    def _set_generating(self, generating: bool):
        """Switch the action button between Send and Stop modes."""
        self._is_generating = generating
        if generating:
            self.send_btn.setText("⏹ Stop")
            self.send_btn.setObjectName("stopBtn")
        else:
            self.send_btn.setText("Send")
            self.send_btn.setObjectName("sendBtn")
        # Re-apply stylesheet so the objectName change takes effect
        self.send_btn.setStyleSheet(self.send_btn.styleSheet())
        self.send_btn.style().unpolish(self.send_btn)
        self.send_btn.style().polish(self.send_btn)

    # ---- Model loading -----------------------------------------------------
    def _load_models(self):
        models = get_available_models()
        self.model_selector.clear()
        for m in models:
            self.model_selector.addItem(m)
        
        # Set mistral as default if available
        for i in range(self.model_selector.count()):
            if "mistral" in self.model_selector.itemText(i):
                self.model_selector.setCurrentIndex(i)
                break
        
        if models:
            self.statusBar().showMessage(f"✓ {len(models)} model(s) available")

    # ---- Conversation list -------------------------------------------------
    def _refresh_conversation_list(self):
        self.conv_list.blockSignals(True)
        self.conv_list.clear()

        sorted_convs = sorted(
            conversations.values(),
            key=lambda c: c.get("created", ""),
            reverse=True,
        )
        for conv in sorted_convs:
            item = QListWidgetItem(conv.get("title", "Untitled"))
            item.setData(Qt.UserRole, conv["id"])
            self.conv_list.addItem(item)
            if conv["id"] == self.current_conversation_id:
                self.conv_list.setCurrentItem(item)

        self.conv_list.blockSignals(False)

    def _on_conversation_selected(self, current: QListWidgetItem, _previous):
        if current is None:
            return
        conv_id = current.data(Qt.UserRole)
        self._load_conversation(conv_id)

    def _load_conversation(self, conv_id: str):
        if conv_id not in conversations:
            return
        self.current_conversation_id = conv_id
        conv = conversations[conv_id]
        self.chat_title.setText(conv.get("title", "Estek Chat Bot"))
        self._render_messages(conv.get("messages", []))

    def _render_messages(self, messages: list):
        """Render all messages as individual bubble widgets."""
        self._clear_chat()

        for msg in messages:
            ts = msg.get("timestamp", "")
            if ts:
                try:
                    ts = datetime.fromisoformat(ts).strftime("%H:%M:%S")
                except Exception:
                    pass
            container, _ = self._create_bubble(msg["role"], msg["content"], ts)
            self.chat_layout.insertWidget(self.chat_layout.count() - 1, container)

        QTimer.singleShot(10, self._scroll_to_bottom)

    def _create_bubble(self, role, content, ts_str=""):
        """Create a message bubble widget. Returns (container, label)."""
        html_content = markdown.markdown(
            content,
            extensions=["extra", "sane_lists"]
        )


        name = "You" if role == "user" else "Assistant"
        ts_html = f'<br><span style="font-size: 11px; opacity: 0.7;">{ts_str}</span>' if ts_str else ""
        html = f'<b>{name}</b><br>{html_content}{ts_html}'


        label = QLabel()
        label.setTextFormat(Qt.RichText)
        label.setWordWrap(True)
        label.setText(html)
        label.setStyleSheet(self._get_bubble_style(role))
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        viewport_w = self.chat_scroll_area.viewport().width()
        if viewport_w < 200:
            viewport_w = 800

        if role == "assistant":
            label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        else:
            label.setMaximumWidth(int(viewport_w * 0.75))  # user stays narrower


        container = QWidget()
        container.setStyleSheet("background: transparent; border: none;")
        h_layout = QHBoxLayout(container)
        h_layout.setContentsMargins(4, 2, 4, 2)

        if role == "user":
            h_layout.addStretch(1)
            h_layout.addWidget(label)
        else:
            h_layout.addWidget(label)

        return container, label

    def _get_bubble_style(self, role):
        """Return Qt stylesheet for a message bubble."""
        if role == "user":
            if self.current_theme == "dark":
                return ("QLabel { background-color: #4c51bf; color: #ffffff; "
                        "border: 2px solid #667eea; border-radius: 18px; "
                        "padding: 12px 16px; font-size: 16px; "
                        "font-family: 'Segoe UI', Arial; }")
            else:
                return ("QLabel { background-color: #667eea; color: #ffffff; "
                        "border: 2px solid #5a67d8; border-radius: 18px; "
                        "padding: 12px 16px; font-size: 16px; "
                        "font-family: 'Segoe UI', Arial; }")
        else:
            if self.current_theme == "dark":
                return ("QLabel { background-color: #2d3748; color: #e2e8f0; "
                        "border: 2px solid #4a5568; border-radius: 18px; "
                        "padding: 12px 16px; font-size: 16px; "
                        "font-family: 'Segoe UI', Arial; }")
            else:
                return ("QLabel { background-color: #e8edf7; color: #0f172a; "
                        "border: 2px solid #cbd5e1; border-radius: 18px; "
                        "padding: 12px 16px; font-size: 16px; "
                        "font-family: 'Segoe UI', Arial; }")

    def _clear_chat(self):
        """Remove all message bubbles from chat layout."""
        while self.chat_layout.count() > 1:  # Keep the stretch at the end
            item = self.chat_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        self._streaming_label = None
        self._streaming_container = None

    def _scroll_to_bottom(self):
        """Scroll chat to bottom."""
        sb = self.chat_scroll_area.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _create_streaming_bubble(self):
        """Create an empty assistant bubble for streaming."""
        container, label = self._create_bubble("assistant", "▌", "")
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, container)
        self._streaming_label = label
        self._streaming_container = container
        QTimer.singleShot(10, self._scroll_to_bottom)

    def _toggle_theme(self):
        """Toggle between light and dark themes."""
        new_theme = "light" if self.current_theme == "dark" else "dark"
        self._apply_theme(new_theme)

    def _toggle_rag(self):
        """Toggle RAG context on/off."""
        self.rag_enabled = not self.rag_enabled
        status = "ON" if self.rag_enabled else "OFF"
        self.rag_toggle_btn.setText(f"🔍 RAG: {status}")
        chunk_count = rag_engine.store.count()
        if self.rag_enabled and chunk_count == 0:
            self.statusBar().showMessage("RAG ON but no data indexed! Click 📥 Index to add a website.", 4000)
        else:
            self.statusBar().showMessage(
                f"RAG {status} - {chunk_count} chunks indexed" if self.rag_enabled 
                else "RAG OFF - Using base model only", 2000
            )

    def _show_rag_manager(self):
        """Show RAG management dialog for indexing websites/files."""
        dialog = QDialog(self)
        dialog.setWindowTitle("RAG Knowledge Base Manager")
        dialog.setMinimumSize(500, 400)
        layout = QVBoxLayout(dialog)
        
        # Stats section
        stats = rag_engine.get_stats()
        stats_label = QLabel(
            f"<h3>📊 Knowledge Base Status</h3>"
            f"<p><b>Total chunks:</b> {stats['total_chunks']}<br>"
            f"<b>Sources indexed:</b> {len(stats['sources'])}<br>"
            f"<b>Embedding model:</b> {stats['embedding_model']}</p>"
        )
        stats_label.setTextFormat(Qt.RichText)
        stats_label.setWordWrap(True)
        layout.addWidget(stats_label)
        
        # Sources list
        if stats['sources']:
            sources_label = QLabel("<b>Indexed sources:</b>")
            layout.addWidget(sources_label)
            sources_list = QListWidget()
            for source in stats['sources']:
                sources_list.addItem(source)
            sources_list.setMaximumHeight(120)
            layout.addWidget(sources_list)
        
        # Separator
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)
        
        # Index URL section
        url_label = QLabel("<h3>🌐 Index a Website</h3><p>Enter a URL to scrape and index:</p>")
        url_label.setTextFormat(Qt.RichText)
        layout.addWidget(url_label)
        
        url_row = QHBoxLayout()
        self._rag_url_input = QTextEdit()
        self._rag_url_input.setPlaceholderText("https://www.example.com")
        self._rag_url_input.setMaximumHeight(36)
        url_row.addWidget(self._rag_url_input)
        
        pages_label = QLabel("Max pages:")
        url_row.addWidget(pages_label)
        
        self._rag_pages_input = QTextEdit()
        self._rag_pages_input.setPlainText("30")
        self._rag_pages_input.setMaximumHeight(36)
        self._rag_pages_input.setMaximumWidth(50)
        url_row.addWidget(self._rag_pages_input)
        
        layout.addLayout(url_row)
        
        index_url_btn = QPushButton("🔍 Scrape & Index Website")
        index_url_btn.setMinimumHeight(40)
        index_url_btn.setCursor(Qt.PointingHandCursor)
        index_url_btn.clicked.connect(lambda: self._start_indexing_url(dialog, stats_label))
        layout.addWidget(index_url_btn)
        
        # Index existing file section
        index_file_btn = QPushButton("📄 Index existing training_data file")
        index_file_btn.setMinimumHeight(36)
        index_file_btn.setCursor(Qt.PointingHandCursor)
        index_file_btn.clicked.connect(lambda: self._index_existing_file(dialog, stats_label))
        layout.addWidget(index_file_btn)
        
        # Clear button
        layout.addStretch()
        clear_btn = QPushButton("🗑️ Clear All Data")
        clear_btn.setMinimumHeight(36)
        clear_btn.setCursor(Qt.PointingHandCursor)
        clear_btn.clicked.connect(lambda: self._clear_rag_data(dialog, stats_label))
        layout.addWidget(clear_btn)
        
        # Progress label
        self._rag_progress_label = QLabel("")
        layout.addWidget(self._rag_progress_label)
        
        dialog.exec()
    
    def _start_indexing_url(self, dialog, stats_label):
        """Start indexing a website URL in a background thread."""
        url = self._rag_url_input.toPlainText().strip()
        if not url:
            QMessageBox.warning(self, "No URL", "Please enter a URL to index.")
            return
        if not url.startswith("http"):
            url = "https://" + url
        
        try:
            max_pages = int(self._rag_pages_input.toPlainText().strip())
        except ValueError:
            max_pages = 999
        
        self._rag_progress_label.setText("⏳ Scraping & indexing... this may take a minute...")
        QApplication.processEvents()
        
        # Run indexing in background thread
        self._indexing_worker = RAGIndexWorker(url, max_pages)
        self._indexing_worker.progress.connect(lambda msg: self._rag_progress_label.setText(msg))
        self._indexing_worker.finished.connect(
            lambda: self._on_indexing_done(stats_label)
        )
        self._indexing_worker.start()
    
    def _on_indexing_done(self, stats_label):
        """Called when website indexing completes."""
        stats = rag_engine.get_stats()
        stats_label.setText(
            f"<h3>📊 Knowledge Base Status</h3>"
            f"<p><b>Total chunks:</b> {stats['total_chunks']}<br>"
            f"<b>Sources indexed:</b> {len(stats['sources'])}<br>"
            f"<b>Embedding model:</b> {stats['embedding_model']}</p>"
        )
        self._rag_progress_label.setText("✓ Indexing complete!")
        self.statusBar().showMessage(f"RAG: {stats['total_chunks']} chunks indexed from {len(stats['sources'])} sources", 3000)
    
    def _index_existing_file(self, dialog, stats_label):
        """Index the existing company_training_data.txt file."""
        data_path = Path(__file__).parent / "training_data" / "company_training_data.txt"
        if not data_path.exists():
            QMessageBox.warning(self, "File Not Found", f"No file at:\n{data_path}")
            return
        
        self._rag_progress_label.setText("⏳ Indexing file...")
        QApplication.processEvents()
        
        rag_engine.index_file(str(data_path))
        self._on_indexing_done(stats_label)
    
    def _clear_rag_data(self, dialog, stats_label):
        """Clear all RAG data."""
        reply = QMessageBox.question(
            self, "Clear RAG Data",
            "Delete all indexed data? You'll need to re-index.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            rag_engine.clear()
            self._on_indexing_done(stats_label)
            self._rag_progress_label.setText("✓ All data cleared")

    # ---- Create / delete / rename conversations ----------------------------
    def _new_conversation(self):
        conv_id = str(uuid.uuid4())
        conversations[conv_id] = {
            "id": conv_id,
            "title": "New Chat",
            "created": datetime.now().isoformat(),
            "messages": [],
        }
        save_conversations()
        self.current_conversation_id = conv_id
        self._refresh_conversation_list()
        self._load_conversation(conv_id)
        self.message_input.setFocus()
        self.statusBar().showMessage("New conversation created")

    def _delete_conversation(self):
        item = self.conv_list.currentItem()
        if item is None:
            QMessageBox.information(self, "No selection", "Please select a conversation to delete.")
            return
        conv_id = item.data(Qt.UserRole)
        reply = QMessageBox.question(
            self, "Delete conversation", 
            f"Are you sure you want to delete '{item.text()}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        # Stop AI if it's generating for this conversation
        if self.current_conversation_id == conv_id and self.worker and self.worker.isRunning():
            self._stop_generation()
        if conv_id in conversations:
            del conversations[conv_id]
            save_conversations()
        if self.current_conversation_id == conv_id:
            self.current_conversation_id = None
            self._clear_chat()
            self.chat_title.setText("Estek Chat Bot")
        self._refresh_conversation_list()
        self.statusBar().showMessage("Conversation deleted")

    def _rename_conversation(self):
        """Rename conversation via dialog (double-click)."""
        item = self.conv_list.currentItem()
        if item is None:
            return
        conv_id = item.data(Qt.UserRole)
        
        old_title = conversations[conv_id]["title"]
        new_title, ok = QInputDialog.getText(
            self, "Rename Conversation", 
            "New name:",
            text=old_title
        )
        
        if ok and new_title.strip():
            conversations[conv_id]["title"] = new_title.strip()
            save_conversations()
            self.chat_title.setText(new_title.strip())
            self._refresh_conversation_list()
            self.statusBar().showMessage(f"Renamed to '{new_title.strip()}'")

    def _show_conv_context_menu(self, pos):
        item = self.conv_list.itemAt(pos)
        if item is None:
            return
        conv_id = item.data(Qt.UserRole)
        
        menu = QMenu(self)
        rename_action = menu.addAction("✏️ Rename")
        menu.addSeparator()
        delete_action = menu.addAction("🗑️ Delete")
        
        action = menu.exec(self.conv_list.mapToGlobal(pos))
        
        if action == rename_action:
            self.conv_list.setCurrentItem(item)
            self._rename_conversation()
        elif action == delete_action:
            self.conv_list.setCurrentItem(item)
            self._delete_conversation()

    # ---- Sending messages --------------------------------------------------
    def _send_message(self):
        text = self.message_input.toPlainText().strip()
        if not text:
            self.statusBar().showMessage("Message cannot be empty", 2000)
            return

        model = self.model_selector.currentText()
        if not model:
            QMessageBox.warning(self, "No model", "No Ollama model selected. Please check if Ollama is running.")
            return

        # Auto-create conversation if needed
        if not self.current_conversation_id or self.current_conversation_id not in conversations:
            conv_id = str(uuid.uuid4())
            title = text[:50] + "..." if len(text) > 50 else text
            conversations[conv_id] = {
                "id": conv_id,
                "title": title,
                "created": datetime.now().isoformat(),
                "messages": [],
            }
            self.current_conversation_id = conv_id
            save_conversations()
            self._refresh_conversation_list()

        conv = conversations[self.current_conversation_id]

        # Update title if it's still the default
        if conv["title"] == "New Chat":
            conv["title"] = text[:50] + ("..." if len(text) > 50 else "")
            self.chat_title.setText(conv["title"])
            self._refresh_conversation_list()

        # Record user message
        conv["messages"].append({
            "role": "user",
            "content": text,
            "timestamp": datetime.now().isoformat(),
        })
        save_conversations()

        self.message_input.clear()

        # Render messages including the new user message
        self._render_messages(conv["messages"])

        # Create streaming bubble for assistant response
        self._create_streaming_bubble()

        # Switch button to Stop mode while waiting
        self._set_generating(True)
        rag_status = " with company context (RAG)" if self.rag_enabled else ""
        self.statusBar().showMessage(f"Waiting for response{rag_status}... ⏳")

        # Prepare messages for Ollama (strip timestamps)
        api_messages = [{"role": m["role"], "content": m["content"]} for m in conv["messages"]]

        # Start streaming worker with RAG flag
        self.worker = ChatWorker(model, api_messages, use_rag=self.rag_enabled)
        self._streaming_text = ""
        self.worker.chunk_received.connect(self._on_chunk)
        self.worker.finished.connect(self._on_response_done)
        self.worker.error_occurred.connect(self._on_response_error)
        self.worker.start()

    def _on_chunk(self, chunk: str):
        if not chunk:
            return
        self._streaming_text += chunk

        if self._streaming_label:
            display_text = sanitize_model_output(self._streaming_text)
            html = markdown.markdown(
                display_text,
                extensions=["extra", "sane_lists"]
            )
            self._streaming_label.setText(f"<b>Assistant</b><br>{html}")

            QTimer.singleShot(10, self._scroll_to_bottom)

    def _stop_generation(self):
        """Stop the currently running AI response."""
        if self.worker and self.worker.isRunning():
            self.worker.request_stop()
            self.statusBar().showMessage("Stopping generation...")

    def _on_response_done(self, full_text: str):
        was_stopped = self.worker and self.worker._stop_requested
        conv = conversations.get(self.current_conversation_id)
        if conv and full_text.strip():
            conv["messages"].append({
                "role": "assistant",
                "content": full_text,
                "timestamp": datetime.now().isoformat(),
            })
            save_conversations()
            self._render_messages(conv["messages"])
        elif conv:
            self._render_messages(conv["messages"])

        self._set_generating(False)
        self.message_input.setFocus()
        if was_stopped:
            self.statusBar().showMessage("Generation stopped ✗")
        elif self.worker and self.worker.rag_sources:
            n = len(self.worker.rag_sources)
            self.statusBar().showMessage(f"Response complete ✓ (RAG: used {n} source{'s' if n != 1 else ''})")
        else:
            self.statusBar().showMessage("Response complete ✓")
        self.worker = None

    def _on_response_error(self, error_msg: str):
        QMessageBox.critical(self, "Ollama Error", f"Failed to get response:\n{error_msg}")
        conv = conversations.get(self.current_conversation_id)
        if conv:
            self._render_messages(conv["messages"])
        self._set_generating(False)
        self.message_input.setFocus()
        self.statusBar().showMessage("Error occurred ✗", 3000)
        self.worker = None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    load_conversations()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = OllamaChatWindow()
    window.show()
    sys.exit(app.exec())
