# ESTEK AI Assistant - Chat App

Chat with ESTEK's AI assistant locally using Ollama + RAG (company knowledge base).

Two modes available:
- **Desktop App** (PySide6) — runs on this computer only
- **Web Server** (Flask) — access from any device on the same network (phone, laptop, tablet)

## Features

✅ **RAG-powered** - Answers from ESTEK's actual product data  
✅ **Model Selection** - Switch between mistral, llama3.2, gemma3, etc.  
✅ **Chat Conversations** - Multiple conversation history  
✅ **Web Access** - Use from phone/tablet/other computers  
✅ **Streaming** - Tokens appear as they generate  
✅ **Dark Theme** - Easy on the eyes  

---

## Complete Setup Guide for Another Laptop

Follow these steps to run this project on a different computer from scratch.

### Step 0: Prerequisites

Make sure your laptop has:
- **Windows 10 or 11** (or Mac/Linux - similar steps)
- **Python 3.9+** (download from [python.org](https://www.python.org/downloads/))
- **At least 8GB RAM**
- **At least 15GB free disk space** (for Ollama models)

### Step 1: Install Ollama

1. Download Ollama from [ollama.ai](https://ollama.ai)
2. Run the installer and follow the default setup
3. Restart your computer after installation
4. Verify installation — open PowerShell and run:
   ```
   ollama --version
   ```

### Step 2: Start Ollama Service

Open PowerShell and run:
```
ollama serve
```

Leave this running in the background. You should see output like:
```
2026/03/08 15:30:45 routes.go:936: [GIN] Listening and serving HTTP on 127.0.0.1:11434
```

Ollama is now ready to use.

### Step 3: Install the Models

Open **another PowerShell window** (keep Ollama running in the first one).

Run these commands to install the 3 chat models and the embedding model:

```
ollama pull mistral:latest
ollama pull llama3.2:latest
ollama pull gemma2:2b
ollama pull nomic-embed-text:latest
```

**What each model is:**
- `mistral` — Fast, accurate, recommended for company Q&A (4.4GB)
- `llama3.2` — Alternative, good for detailed answers (2.0GB)
- `gemma2:2b` — Lightweight, good for fast responses (1.6GB)
- `nomic-embed-text` — **REQUIRED** for RAG embeddings, converts text to vectors (274MB)

**⚠️ Important:** You MUST install `nomic-embed-text`. Without it, the RAG will not work and you'll get "embedding model not found" error.

Pulling takes 2-10 minutes per model depending on internet speed. You'll see download progress.

Verify they all installed:
```
ollama list
```

You should see output like:
```
NAME                        ID              SIZE      MODIFIED
mistral:latest              2ae6f6dd2e11    4.4 GB    8 minutes ago
llama3.2:latest             2bea1f0a7bbf    2.0 GB    6 minutes ago
gemma2:2b                   ff500f86f1db    1.6 GB    4 minutes ago
nomic-embed-text:latest     3830eba30df5    274 MB    5 minutes ago
```

### Step 4: Copy the Project Files

**Option A: If you have the files on USB/network:**
1. Copy the entire `OllamaChat` folder to your computer
2. Note the path (e.g., `C:\Users\YourName\OllamaChat`)

**Option B: If you have Git:**
```
cd C:\Users\YourName
git clone <repository-url>
cd OllamaChat
```

### Step 5: Set Up Python Environment

Open PowerShell in the `OllamaChat` folder:

```
cd C:\Users\YourName\OllamaChat
```

Create a Python virtual environment:
```
python -m venv venv
```

Activate it:
```
.\venv\Scripts\Activate
```

You should see `(venv)` at the start of each line in PowerShell.

### Step 6: Install Dependencies

```
pip install -r requirements_chat.txt
```

This installs:
- `ollama` — Python client for Ollama
- `numpy` — For embeddings and vector operations
- `PySide6` — For the desktop app GUI
- `flask` — For the web server

Installation takes 2-5 minutes.

---

## Setup (First Time Only - Existing Installation)

If you've already done the steps above on this computer:

```
cd C:\Users\gztan\OllamaChat
.\venv\Scripts\Activate
pip install -r requirements_chat.txt
```

Make sure Ollama is running:
```
ollama serve
```

---

## Option A: Desktop App (This Computer Only)

```
cd C:\Users\gztan\OllamaChat
.\venv\Scripts\Activate
python ollama_chat_app.py
```

---

## Option B: Web Server (Access from Phone / Other Devices)

### Step 1: Start the server on this computer

Open a terminal and run:
```
cd C:\Users\gztan\OllamaChat
.\venv\Scripts\Activate
python web_chat_app.py
```

You will see output like:
```
==================================================
  ESTEK RAG Chat Server
  RAG Database: 33 chunks indexed
  Model: mistral
==================================================

  Local:   http://localhost:5000
  Network: http://192.168.236.1:5000
```

### Step 2: Open in your phone/other device

1. Make sure your phone is on the **same WiFi** as this computer
2. Open your phone browser (Chrome, Safari, etc.)
3. Type this URL in the address bar:

```
http://192.168.236.1:5000
```

4. That's it! You can now chat with the ESTEK AI assistant from your phone.

> **Note:** The IP address may change if you reconnect to WiFi. Check the terminal output for the current "Network" address.

### Step 3: To stop the server

Press `Ctrl+C` in the terminal where the server is running.

### Firewall (if other devices can't connect)

Run this once in PowerShell (as Administrator):
```
netsh advfirewall firewall add rule name="ESTEK Chat" dir=in action=allow protocol=TCP localport=5000
```

---


## How to Use

1. **Start a New Chat** - Click "+ New Chat" button in the sidebar
2. **Type a Message** - Write in the input field
3. **Send** - Click Send or press Enter
4. **View History** - All conversations saved in sidebar
5. **Delete Chat** - Hover over conversation and click Delete
6. **Switch Models** - Use dropdown at top right

## File Structure

```
OllamaChat/
├── ollama_chat_app.py          ← Desktop app (PySide6)
├── web_chat_app.py             ← Web server (Flask) - for phone/network access
├── rag_engine.py               ← RAG engine (vector search + retrieval)
├── requirements_chat.txt       ← Dependencies
├── conversations.json          ← Saved conversations
├── templates/
│   ├── index.html              ← Desktop web interface
│   └── web_chat.html           ← Web server chat interface
├── training_data/
│   └── estechs_complete.txt    ← Company knowledge base (curated)
└── rag_database/               ← Embeddings + indexed chunks
```

## Conversation Storage

Conversations are automatically saved to `conversations.json` with:
- Conversation ID (UUID)
- Title (first 50 chars of first message)
- Creation date
- All messages with timestamps
- Model used

## Troubleshooting

### Setup & Installation Issues

**"Python is not recognized"**
- Python not installed or not in PATH
- Solution: Restart your computer after installing Python
- Or: Use the full path: `C:\Users\YourName\AppData\Local\Programs\Python\Python312\python.exe -m venv venv`

**"Ollama is not recognized"**
- Ollama not installed
- Solution: Download and install from [ollama.ai](https://ollama.ai), then restart your computer

**"Failed to connect to Ollama"**
- Ollama service not running
- Solution: Open a PowerShell and run `ollama serve`
- Check it's showing: `Listening and serving HTTP on 127.0.0.1:11434`

**"No models found" or "ConnectionError"**
- Models not pulled yet
- Solution: Run `ollama pull mistral:latest` (wait for download to complete)
- Verify: `ollama list` should show the models

**"RAG Embedding Error" or "nomic-embed-text not found"** ⚠️
- The embedding model wasn't installed
- Solution: This is the model used for company knowledge base (RAG)
  ```
  ollama pull nomic-embed-text:latest
  ```
- Wait for it to download (~5-10 minutes), then restart the app
- Verify: `ollama list` should show `nomic-embed-text:latest`
- **This model is REQUIRED for RAG to work** — without it, you'll get embedding errors

**"ModuleNotFoundError: No module named 'xxx'"**
- Dependencies not installed
- Solution: 
  ```
  .\venv\Scripts\Activate
  pip install -r requirements_chat.txt
  ```

**"'venv' is not an installed package"**
- Virtual environment not created
- Solution:
  ```
  python -m venv venv
  .\venv\Scripts\Activate
  ```

### Runtime Issues

**The app won't start**
- Make sure virtual environment is activated (you see `(venv)` in PowerShell)
- Make sure Ollama is running in another terminal (`ollama serve`)
- Try: `python ollama_chat_app.py`

**"Port 5000 already in use" (Web Server)**
- Another app is using port 5000
- Solution: Kill the process:
  ```
  Get-NetTCPConnection -LocalPort 5000 | Stop-Process -Force
  ```
- Then restart the web server

**Web server: "Can't connect from phone"**
- Check that phone and computer are on same WiFi
- Check firewall: Run this in PowerShell (as Administrator):
  ```
  netsh advfirewall firewall add rule name="ESTEK Chat" dir=in action=allow protocol=TCP localport=5000
  ```
- Verify you're using correct IP: Check terminal output for "Network: http://xxx.xxx.xxx.xxx:5000"

**Models not showing in dropdown**
- Server might be serving from cache
- Solution: Kill the web server (`Ctrl+C`) and restart it
- Or: Clear browser cache (Ctrl+Shift+Del)

## Keyboard Shortcuts

- **Enter** - Send message
- **Shift+Enter** - New line in message

## Future Enhancements

- [ ] Image support
- [ ] Code syntax highlighting
- [ ] Export conversations as PDF
- [ ] Dark mode toggle
- [ ] Temperature/parameter adjustment
- [ ] Streaming responses

Enjoy your local AI! 🚀

## Sample Questions to Try

**Products & Sales:**
- "What material solutions do we offer for QFN molding?"
- "Which of our machines can handle 300mm wafers?"
- "What are the specs of the EDS15?"
- "Do we have any products suitable for LED manufacturing?"
- "What molding machines are compatible with our ETFE film?"

**Company & Operations:**
- "What is our company registration number?"
- "What are our core business areas?"
- "What is our company's mission and vision?"
- "What positions are we currently hiring for?"

**Customer-Facing:**
- "A customer needs a solution for wafer dicing coolant — what do we offer?"
- "What test sockets do we sell that can replace Johnstech?"
- "What thermal management products do we have?"
- "How can a customer contact us?"

**Competitive / Strategic:**
- "What advantages does our SRC socket have over POGO sockets?"
- "What is the throughput of our EDS15 die sorter?"
- "Which of our products are under development?"
- "What industries do our thermal products serve?"
