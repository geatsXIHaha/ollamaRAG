# RAG Database Training & Data Insertion Guide

## Overview
You have **3 main methods** to populate your RAG database with accurate data.

---

## **Method 1: From a Text File** ✅ RECOMMENDED

**Best for:** Curated company information, product specs, documentation you control

### Create your training file:

Create `training_data/estechs_data.txt`:

```
UDM100 De-panelling System
The UDM100 is a high-performance de-panelling system using ultrasonic technique.
Dimensions: 1500 x 1000 x 2000mm
Weight: 1000kg
Power: 2.4KVA (240VAC Single Phase)
Operating Temperature: 20-30°C
Wafer Ring Sizes: 8" and 12"
Conversion Time: 5 minutes

---

EWS300 Wafer Inspection System
The EWS300 is a microscopic wafer inspection system.
Features: Macro defect detection, wafer mapping, KLARF output
Output: Wafer Map, SPC Analysis Report, KLARF
Automation: SECS/GEM compatible
Twin arm wafer robot with slot sensor

---

Material Solutions
ESTechs offers:
- Functional Films (FAM Release Film, High-temp tape)
- Chemical Solutions (Clean Dice, Flux cleaner, Slurry)
- Test Division Products (SRC Socket, Spring Probe)
- Thermal Heat Solutions (Thermal tape, High-temp materials)
```

### Index it:

**From terminal:**
```bash
python rag_engine.py index-file training_data/estechs_data.txt
```

**From chat app UI:**
1. Click **📥 Index** button in header
2. Click **📄 Index existing training_data file**
3. Done! Status bar shows "Indexing complete"

---

## **Method 2: From Website** ✅ EASY

**Best for:** When website content is accurate and up-to-date

### From terminal:
```bash
python rag_engine.py index-url https://estechs.com 999
```
(999 pages = scrape everything)

### From chat app UI:
1. Click **📥 Index** button
2. Enter URL: `https://estechs.com`
3. Max pages: `999`
4. Click **🔍 Scrape & Index Website**
5. Wait 3-5 minutes

---

## **Method 3: Programmatic Insertion** ✅ MOST CONTROL

**Best for:** Custom data processing, combining multiple sources, precise formatting

### Use the provided script:

Edit `add_training_data.py` to define your chunks:

```python
from rag_engine import RAGEngine
rag = RAGEngine()

chunks = [
    {
        "text": "Your detailed product description here...",
        "section": "Product Category",
        "title": "Product Name",
        "metadata": {
            "title": "Product Name",
            "section": "Product Category",
            "url": "https://your-url.com"
        }
    },
    # Add more chunks...
]

rag._store_chunks(chunks, "https://your-source.com")
stats = rag.get_stats()
print(f"Total chunks: {stats['total_chunks']}")
```

### Run it:
```bash
python add_training_data.py
```

---

## **Best Practices for Accurate Data**

### 1. **Structure your content clearly**
```
DO ✅:
Title: UDM100
Description: High-performance de-panelling system
Specs:
- Dimensions: 1500mm x 1000mm x 2000mm
- Power: 2.4KVA
- Temp: 20-30°C

DON'T ❌:
UDM100 is a thing that depanels stuff with dimensions around 1500mm or so

```

### 2. **Group related information**
```
DO ✅:
ALL product info (title, description, specs, features) in ONE chunk
→ RAG groups it together during retrieval

DON'T ❌:
Title in one chunk
Description in another chunk
Specs in third chunk
→ Model may split them up, losing context
```

### 3. **Remove noise**
- ❌ Navigation menus
- ❌ Footer/copyright notices
- ❌ Unrelated marketing fluff
- ❌ Duplicate information

### 4. **Be specific** 
- Use exact model numbers (UDM100, EWS300)
- Include all specifications
- List all features and benefits
- Add use cases / applications

---

## **Quick Reference: CLI Commands**

```bash
# Index a file
python rag_engine.py index-file training_data/myfile.txt

# Index a website
python rag_engine.py index-url https://example.com 999

# Query the database (test)
python rag_engine.py query "What is UDM100?"

# View stats
python rag_engine.py stats

# Clear everything
python rag_engine.py clear
```

---

## **Current Database Status**

To check what's in your database:

```bash
python rag_engine.py stats
```

Current: **3 curated chunks from estechs.com/curated-products**

---

## **Next Steps**

1. **Add comprehensive product data** using Method 1 or 3
2. **Test queries** in the chat app
3. **Refine content** if answers aren't precise enough
4. **Expand coverage** to include all products, services, company info
5. **Use RAG ON** for most accurate customer-facing answers

---

## **Troubleshooting**

### If answers are still inaccurate:
- Check that data was added: `python rag_engine.py stats`
- Search the database: `python rag_engine.py query "your question"`
- Look at the retrieval context in test script

### If data doesn't appear in queries:
- Embeddings may not match query terms
- Try using exact model names (UDM100, not "the depanelling thing")
- Add synonyms / related terms in your training data

### If you want to update data:
- Run `python rag_engine.py clear` to delete everything
- Add new data with your preferred method
- Test with queries

---

## **Pro Tips**

✅ **Use Method 1 (text file)** for best control and accuracy
✅ **Structure data with clear sections** for better retrieval
✅ **Include specifications and features** separately so models can cite them
✅ **Test with simple queries** first ("What is UDM100?") then complex ones
✅ **Keep updating** as your products change
✅ **Test RAG ON vs RAG OFF** to verify accuracy

**Total database size:** 252 chunks = enough for ~50 pages of detailed info
