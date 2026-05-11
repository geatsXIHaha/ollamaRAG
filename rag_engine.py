"""
RAG Engine - Smart Retrieval-Augmented Generation (v2)
Uses Ollama embeddings + local numpy vector store for accurate Q&A from website content.

v2 Improvements:
  - Playwright-based scraper for JS-rendered pages
  - Metadata-aware chunking (URL, title, section heading per chunk)
  - Catalog-aware retrieval (detects "list" queries, retrieves more chunks)
  - Better deduplication and scoring

No external database needed — stores embeddings as numpy arrays on disk.
"""

import json
import re
import requests
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup, NavigableString

import ollama

# Playwright is optional — falls back to requests if not available
try:
    from playwright.sync_api import sync_playwright
    HAS_PLAYWRIGHT = True
except ImportError:
    HAS_PLAYWRIGHT = False


# ---------------------------------------------------------------------------
# Noise / footer patterns to strip from scraped text
# ---------------------------------------------------------------------------

NOISE_PATTERNS = [
    r'©\s*\d{4}\s*Estek\s*Group[^\n]*',
    r'All Rights Reserved[^\n]*',
    r'CMS Web Design by AEIOU STUDIO[^\n]*',
    r'\|\|\s*CMS Web Design[^\n]*',
]

# Lines that are exact duplicates of nav/menu items (will be stripped)
NAV_NOISE_PHRASES = [
    'Home About Us Company Overview Mission & Vision Our Technology Why Us Products & Services Core Business Material Solutions Automation Equipments Careers Contact Us',
    'Company Overview Mission & Vision Our Technology',
    'Core Business Material Solutions Automation Equipments',
    'Products & Services Core Business Material Solutions Automation Equipments Careers Contact Us',
    'Our Technology Why Us Contact Us',
    'Home About Us Company Overview Mission & Vision Our Technology Why Us',
]


def _clean_text(text: str) -> str:
    """Remove footer, copyright, and nav noise from scraped text."""
    for pattern in NOISE_PATTERNS:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    # Remove lines that are just nav menu repetitions
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Skip if line is entirely a nav phrase
        is_nav = False
        for nav in NAV_NOISE_PHRASES:
            if stripped == nav or stripped.startswith(nav):
                is_nav = True
                break
        if not is_nav:
            cleaned.append(line)
    return '\n'.join(cleaned)


def _normalize_url(url: str) -> str:
    """Normalize URL to prevent duplicate page scraping.
    Treats estechs.com/?page_id=X, estechs.com/index.php?page_id=X,
    and http vs https variants as the same page.
    """
    url = url.split('#')[0].rstrip('/')
    # Normalize scheme to https
    url = re.sub(r'^http://', 'https://', url)
    # Remove /index.php — treat /index.php?page_id=X same as /?page_id=X
    url = url.replace('/index.php?', '/?')
    url = url.replace('/index.php', '')
    return url


# ---------------------------------------------------------------------------
# Text chunking (metadata-aware)
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100,
               metadata: Optional[Dict] = None) -> List[Dict]:
    """
    Split text into overlapping chunks by sentences.
    Each chunk is a dict: {"text": ..., "metadata": {"url", "title", "section"}}.

    Overlap ensures context isn't lost at chunk boundaries.
    Chunk size ~500 chars is optimal for embeddings.
    """
    if metadata is None:
        metadata = {}

    lines = text.split('\n')
    current_section = metadata.get("section", "")
    chunks: List[Dict] = []
    current_chunk = ""

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Detect section headings (## Heading or ALL-CAPS lines)
        if line.startswith('## '):
            current_section = line.lstrip('# ').strip()
            # If we have accumulated text, flush it as a chunk
            if current_chunk.strip() and len(current_chunk.strip()) > 50:
                chunks.append({
                    "text": current_chunk.strip(),
                    "metadata": {**metadata, "section": current_section}
                })
                current_chunk = ""
            continue

        # Split line into sentences for finer control
        sentences = re.split(r'(?<=[.!?])\s+', line)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
                chunks.append({
                    "text": current_chunk.strip(),
                    "metadata": {**metadata, "section": current_section}
                })
                # Overlap: keep tail of previous chunk
                words = current_chunk.split()
                overlap_words = words[-overlap // 5:] if len(words) > overlap // 5 else words
                current_chunk = " ".join(overlap_words) + " " + sentence
            else:
                current_chunk += " " + sentence if current_chunk else sentence

    if current_chunk.strip() and len(current_chunk.strip()) > 50:
        chunks.append({
            "text": current_chunk.strip(),
            "metadata": {**metadata, "section": current_section}
        })

    return chunks


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Simple Vector Store (numpy-based, no external DB needed)
# ---------------------------------------------------------------------------

class VectorStore:
    """
    Lightweight local vector store using numpy.
    Saves/loads to disk as .npz + .json files.
    Works with any Python version — no pydantic/chromadb issues.
    
    Documents now include metadata: {"text", "source", "title", "section", "url"}
    """
    
    def __init__(self, store_path: str):
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        
        self.embeddings_file = self.store_path / "embeddings.npz"
        self.docs_file = self.store_path / "documents.json"
        
        self.embeddings: Optional[np.ndarray] = None
        self.documents: List[Dict] = []
        self._load()
    
    def _load(self):
        """Load stored embeddings and documents from disk."""
        if self.embeddings_file.exists() and self.docs_file.exists():
            data = np.load(self.embeddings_file)
            self.embeddings = data["embeddings"]
            with open(self.docs_file, 'r', encoding='utf-8') as f:
                self.documents = json.load(f)
    
    def _save(self):
        """Persist embeddings and documents to disk."""
        if self.embeddings is not None:
            np.savez_compressed(self.embeddings_file, embeddings=self.embeddings)
        with open(self.docs_file, 'w', encoding='utf-8') as f:
            json.dump(self.documents, f, ensure_ascii=False)
    
    def count(self) -> int:
        return len(self.documents)
    
    def add(self, chunks: List[Dict], embeddings: List[List[float]]):
        """
        Add new documents with their embeddings.
        Each chunk is {"text": ..., "source": ..., "title": ..., "section": ..., "url": ...}.
        """
        new_embeddings = np.array(embeddings, dtype=np.float32)
        
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
        
        self.documents.extend(chunks)
        self._save()
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        """
        Find top_k most similar documents using cosine similarity.
        Returns list of dicts with text, source, metadata, and score.
        """
        if self.embeddings is None or len(self.documents) == 0:
            return []
        
        query_vec = np.array(query_embedding, dtype=np.float32)
        
        # Cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_vec)
        norms = np.maximum(norms, 1e-10)
        similarities = np.dot(self.embeddings, query_vec) / norms
        
        k = min(top_k, len(self.documents))
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        results = []
        for idx in top_indices:
            doc = self.documents[idx]
            results.append({
                "text": doc.get("text", ""),
                "source": doc.get("source", ""),
                "title": doc.get("title", ""),
                "section": doc.get("section", ""),
                "url": doc.get("url", ""),
                "score": float(similarities[idx])
            })
        
        return results
    
    def clear(self):
        """Delete all stored data."""
        self.embeddings = None
        self.documents = []
        if self.embeddings_file.exists():
            self.embeddings_file.unlink()
        if self.docs_file.exists():
            self.docs_file.unlink()
    
    def get_sources(self) -> List[str]:
        """Get unique source list."""
        return list(set(doc.get("source", "") for doc in self.documents))


# ---------------------------------------------------------------------------
# Website Scraper (Playwright-powered for JS rendering)
# ---------------------------------------------------------------------------

class WebScraper:
    """
    Scrape and clean website content for RAG indexing.
    Uses Playwright (headless Chromium) for JS-rendered pages.
    Falls back to requests if Playwright is not installed.
    Reuses a single browser instance for efficiency.
    """
    
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        self.visited = set()
    
    def _fetch_html_requests(self, url: str) -> Optional[str]:
        """Fallback: fetch HTML via requests (no JS rendering)."""
        try:
            response = requests.get(url, timeout=15, headers=self.headers)
            response.raise_for_status()
            return response.text
        except Exception as e:
            print(f"  ✗ Failed to fetch {url}: {e}")
            return None
    
    def _extract_structured_content(self, soup: BeautifulSoup, url: str) -> List[Dict]:
        """
        FIX 8: Extract content with TITLE + DESCRIPTION as cohesive units.
        - Find each heading (h1-h6)
        - Group it with ALL following content until the next heading
        - This ensures "UDM100" title stays with its full description, specs, tables, etc.
        Returns list of {"text", "section"} segments.
        """
        # Remove noise elements
        for tag in soup(["script", "style", "nav", "footer", "header",
                         "aside", "noscript", "iframe", "form", "svg"]):
            tag.decompose()
        
        # Also remove elements with common footer/copyright classes
        for tag in soup.find_all(attrs={"class": re.compile(r'footer|copyright|cookie|menu|nav', re.I)}):
            tag.decompose()
        for tag in soup.find_all(attrs={"id": re.compile(r'footer|copyright|cookie', re.I)}):
            tag.decompose()
        
        segments = []
        seen_text_blocks = set()  # Deduplicate within a page
        
        # Get all main content elements in DOM order
        all_elements = soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6',
                                      'p', 'table', 'ul', 'ol', 'div', 'article', 'section', 'main'])
        
        i = 0
        while i < len(all_elements):
            elem = all_elements[i]
            
            # --- Check if this is a heading ---
            if elem.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                section_title = elem.get_text(separator=" ", strip=True)
                if not section_title or len(section_title) < 3:
                    i += 1
                    continue
                
                # Skip noise headings
                if any(noise in section_title for noise in ['AEIOU STUDIO', 'menu', 'cookie']):
                    i += 1
                    continue
                
                # --- Collect all content until next heading ---
                chunk_parts = [section_title]  # Start with the title
                i += 1
                
                # Keep collecting siblings until we hit another heading or end
                while i < len(all_elements):
                    next_elem = all_elements[i]
                    
                    # Stop if we hit another heading
                    if next_elem.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                        break
                    
                    # Extract content from various element types
                    if next_elem.name in ['p', 'div', 'article', 'section', 'main']:
                        text = next_elem.get_text(separator=" ", strip=True)
                        if text and len(text) > 15:
                            # Skip noise
                            if not any(n in text for n in ['AEIOU STUDIO', 'All Rights Reserved', '© 2026 Estek', '© 2025 Estek', '© Estek Group']):
                                chunk_parts.append(text)
                    
                    # Extract from tables
                    elif next_elem.name == 'table':
                        table_text = self._extract_table_text(next_elem)
                        if table_text:
                            chunk_parts.append(table_text)
                    
                    # Extract from lists
                    elif next_elem.name in ['ul', 'ol']:
                        list_text = self._extract_list_text(next_elem)
                        if list_text:
                            chunk_parts.append(list_text)
                    
                    i += 1
                
                # --- Combine all parts ---
                if chunk_parts:
                    combined_text = "\n\n".join(chunk_parts)
                    combined_text = _clean_text(combined_text.strip())
                    
                    if combined_text and len(combined_text) > 30:
                        # Avoid duplicates
                        text_key = combined_text[:100].lower()
                        if text_key not in seen_text_blocks:
                            seen_text_blocks.add(text_key)
                            segments.append({
                                "text": combined_text,
                                "section": section_title
                            })
            else:
                i += 1
        
        return segments
    
    def _extract_table_text(self, table) -> str:
        """Extract readable text from a table."""
        rows = []
        for tr in table.find_all('tr'):
            cells = tr.find_all(['td', 'th'])
            row_text = ' | '.join([c.get_text(separator=' ', strip=True) for c in cells if c.get_text(strip=True)])
            if row_text and not any(n in row_text for n in ['AEIOU', 'Copyright', '©']):
                rows.append(row_text)
        return "\n".join(rows) if rows else ""
    
    def _extract_list_text(self, lst) -> str:
        """Extract readable text from a list."""
        items = []
        for li in lst.find_all('li', recursive=False):
            text = li.get_text(separator=' ', strip=True)
            if text and len(text) > 5 and not any(n in text for n in ['AEIOU', 'Copyright', '©']):
                items.append(f"• {text}")
        return "\n".join(items) if items else ""
    
    def _extract_entity_chunks(self, soup: BeautifulSoup, url: str) -> List[Dict]:
        """
        FIX 1: Detect lists & tables and create atomic entity chunks.
        Each <li> item or <td>/<tr> cell under a product/service heading
        becomes its own small chunk that embeds perfectly.
        """
        entity_segments = []
        seen_entities = set()
        
        # Headings that likely contain product/service lists
        ENTITY_HEADING_PATTERNS = re.compile(
            r'product|service|machine|equipment|solution|material|'
            r'automation|offering|portfolio|capability|feature|system',
            re.IGNORECASE
        )
        
        # ---- Extract from <ul>/<ol> lists ----
        for heading in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
            heading_text = heading.get_text(strip=True)
            if not heading_text:
                continue
            
            # Find the next list sibling(s) after this heading
            for sibling in heading.find_next_siblings():
                if sibling.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                    break  # Stop at next heading
                
                # Process <ul> and <ol> lists
                lists = []
                if sibling.name in ['ul', 'ol']:
                    lists.append(sibling)
                else:
                    lists.extend(sibling.find_all(['ul', 'ol']))
                
                for lst in lists:
                    for li in lst.find_all('li', recursive=False):
                        item_text = li.get_text(separator=' ', strip=True)
                        if not item_text or len(item_text) < 5:
                            continue
                        # Skip noise
                        if any(n in item_text for n in ['AEIOU STUDIO', 'All Rights Reserved', '©']):
                            continue
                        entity_key = item_text[:80].lower()
                        if entity_key in seen_entities:
                            continue
                        seen_entities.add(entity_key)
                        
                        # Determine entity type from heading
                        entity_type = 'entity'
                        if ENTITY_HEADING_PATTERNS.search(heading_text):
                            entity_type = 'product'
                        
                        entity_segments.append({
                            "text": f"{heading_text}: {item_text}",
                            "section": heading_text,
                            "_entity_type": entity_type
                        })
        
        # ---- Extract from <table> rows ----
        for table in soup.find_all('table'):
            # Find the closest heading before this table
            table_heading = ""
            for prev in table.find_all_previous(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
                table_heading = prev.get_text(strip=True)
                break
            
            for row in table.find_all('tr'):
                cells = row.find_all(['td', 'th'])
                cell_texts = [c.get_text(separator=' ', strip=True) for c in cells if c.get_text(strip=True)]
                if not cell_texts:
                    continue
                row_text = ' | '.join(cell_texts)
                if len(row_text) < 5:
                    continue
                if any(n in row_text for n in ['AEIOU STUDIO', 'All Rights Reserved', '©']):
                    continue
                entity_key = row_text[:80].lower()
                if entity_key in seen_entities:
                    continue
                seen_entities.add(entity_key)
                
                prefix = f"{table_heading}: " if table_heading else ""
                entity_segments.append({
                    "text": f"{prefix}{row_text}",
                    "section": table_heading or "Table",
                    "_entity_type": "product" if ENTITY_HEADING_PATTERNS.search(table_heading) else "entity"
                })
        
        # ---- Also extract standalone <li> items not under headings ----
        for li in soup.find_all('li'):
            item_text = li.get_text(separator=' ', strip=True)
            if not item_text or len(item_text) < 10 or len(item_text) > 200:
                continue
            if any(n in item_text for n in ['AEIOU STUDIO', 'All Rights Reserved', '©']):
                continue
            entity_key = item_text[:80].lower()
            if entity_key in seen_entities:
                continue
            seen_entities.add(entity_key)
            
            # Find closest heading
            closest_heading = ""
            for prev in li.find_all_previous(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
                closest_heading = prev.get_text(strip=True)
                break
            
            if closest_heading:
                entity_segments.append({
                    "text": f"{closest_heading}: {item_text}",
                    "section": closest_heading,
                    "_entity_type": "entity"
                })
        
        if entity_segments:
            print(f"    → Extracted {len(entity_segments)} entity chunks")
        
        return entity_segments
    
    def _parse_page(self, html: str, url: str) -> Dict:
        """Parse HTML into structured page data."""
        soup = BeautifulSoup(html, 'html.parser')
        title = soup.title.string.strip() if soup.title and soup.title.string else url
        
        segments = self._extract_structured_content(soup, url)
        
        full_content = "\n".join(seg["text"] for seg in segments)
        full_content = re.sub(r'\n{3,}', '\n\n', full_content)
        full_content = re.sub(r'  +', ' ', full_content)
        
        return {
            "url": url,
            "title": title,
            "content": full_content.strip(),
            "segments": segments
        }
    
    def scrape_url(self, url: str) -> Dict:
        """
        Scrape a single URL (standalone, launches its own browser).
        For batch use, prefer discover_and_scrape().
        """
        if HAS_PLAYWRIGHT:
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    page = browser.new_page()
                    page.set_extra_http_headers(self.headers)
                    page.goto(url, wait_until="networkidle", timeout=30000)
                    page.wait_for_timeout(1500)
                    html = page.content()
                    browser.close()
                    return self._parse_page(html, url)
            except Exception as e:
                print(f"  ⚠ Playwright failed for {url}: {e}, falling back to requests")
        
        html = self._fetch_html_requests(url)
        if not html:
            return {"url": url, "title": "", "content": "", "segments": []}
        return self._parse_page(html, url)
    
    def discover_and_scrape(self, base_url: str, max_pages: int = 999,
                            progress_callback=None) -> List[Dict]:
        """
        Discover all linked pages and scrape them using a SINGLE browser session.
        Returns list of {"url", "title", "content", "segments"} dicts.
        """
        base_domain = urlparse(base_url).netloc
        skip_patterns = ['.pdf', '.jpg', '.png', '.gif', '.zip', '.mp4',
                        '.svg', '.ico', '.css', '.js', '.jpeg', '.webp',
                        'mailto:', 'tel:', 'javascript:', 'login', 'signin',
                        'cart', 'checkout', 'wp-admin', 'wp-json',
                        '#', '?add-to-cart', '/feed']
        
        if HAS_PLAYWRIGHT:
            return self._discover_and_scrape_playwright(
                base_url, base_domain, max_pages, skip_patterns, progress_callback)
        else:
            return self._discover_and_scrape_requests(
                base_url, base_domain, max_pages, skip_patterns, progress_callback)
    
    def _discover_and_scrape_playwright(self, base_url, base_domain, max_pages,
                                         skip_patterns, progress_callback) -> List[Dict]:
        """Discovery + scraping in one Playwright browser session."""
        print(f"🔍 Discovering & scraping {base_url} (Playwright)...")
        
        results = []
        to_visit = [base_url]
        visited_normalized = set()  # Track normalized URLs to avoid duplicates
        seen_content_hashes = set()  # Deduplicate pages with identical content
        
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.set_extra_http_headers(self.headers)
            
            while to_visit and len(results) < max_pages:
                url = to_visit.pop(0)
                url = url.split('#')[0].rstrip('/')
                
                norm_url = _normalize_url(url)
                if norm_url in visited_normalized:
                    continue
                visited_normalized.add(norm_url)
                
                if any(pat in url.lower() for pat in skip_patterns):
                    continue
                
                try:
                    page.goto(url, wait_until="networkidle", timeout=20000)
                    page.wait_for_timeout(1500)
                    
                    # Discover links
                    links = page.eval_on_selector_all(
                        'a[href]',
                        'elements => elements.map(e => e.href)'
                    )
                    for link in links:
                        full_url = link.split('#')[0].rstrip('/')
                        norm_link = _normalize_url(full_url)
                        if (urlparse(full_url).netloc == base_domain
                            and norm_link not in visited_normalized
                            and not any(pat in full_url.lower() for pat in skip_patterns)):
                            to_visit.append(full_url)
                    
                    # Scrape this page
                    html = page.content()
                    page_data = self._parse_page(html, url)
                    
                    if page_data["content"] and len(page_data["content"]) > 50:
                        # Content-level dedup: skip if identical content already scraped
                        content_hash = hash(page_data["content"][:500])
                        if content_hash in seen_content_hashes:
                            print(f"  ⏩ Skipping duplicate content: {url}")
                            continue
                        seen_content_hashes.add(content_hash)
                        
                        results.append(page_data)
                        msg = f"  ✓ [{len(results)}] {page_data['title'][:60]}"
                        print(msg)
                        if progress_callback:
                            progress_callback(f"⏳ Scraping [{len(results)}] {page_data['title'][:40]}...")
                    
                except Exception as e:
                    print(f"  ⚠ Error on {url}: {e}")
            
            browser.close()
        
        print(f"✓ Scraped {len(results)} unique pages from {base_domain}")
        return results
    
    def _discover_and_scrape_requests(self, base_url, base_domain, max_pages,
                                       skip_patterns, progress_callback) -> List[Dict]:
        """Fallback: discovery + scraping via requests only."""
        print(f"🔍 Discovering & scraping {base_url} (requests fallback)...")
        
        results = []
        to_visit = [base_url]
        visited_normalized = set()
        seen_content_hashes = set()
        
        while to_visit and len(results) < max_pages:
            url = to_visit.pop(0)
            url = url.split('#')[0].rstrip('/')
            
            norm_url = _normalize_url(url)
            if norm_url in visited_normalized:
                continue
            visited_normalized.add(norm_url)
            
            if any(pat in url.lower() for pat in skip_patterns):
                continue
            
            try:
                html = self._fetch_html_requests(url)
                if not html:
                    continue
                
                soup = BeautifulSoup(html, 'html.parser')
                for link in soup.find_all('a', href=True):
                    href = link['href']
                    full_url = urljoin(url, href).split('#')[0].rstrip('/')
                    norm_link = _normalize_url(full_url)
                    if (urlparse(full_url).netloc == base_domain
                        and norm_link not in visited_normalized
                        and not any(pat in full_url.lower() for pat in skip_patterns)):
                        to_visit.append(full_url)
                
                page_data = self._parse_page(html, url)
                if page_data["content"] and len(page_data["content"]) > 50:
                    content_hash = hash(page_data["content"][:500])
                    if content_hash in seen_content_hashes:
                        print(f"  ⏩ Skipping duplicate content: {url}")
                        continue
                    seen_content_hashes.add(content_hash)
                    
                    results.append(page_data)
                    msg = f"  ✓ [{len(results)}] {page_data['title'][:60]}"
                    print(msg)
                    if progress_callback:
                        progress_callback(f"⏳ Scraping [{len(results)}] {page_data['title'][:40]}...")
                
            except Exception as e:
                print(f"  ⚠ Error on {url}: {e}")
        
        print(f"✓ Scraped {len(results)} unique pages from {base_domain}")
        return results


# ---------------------------------------------------------------------------
# RAG Engine (v2 — metadata-aware, catalog-aware)
# ---------------------------------------------------------------------------

# Keywords that indicate a "list" or "catalog" query — retrieve more chunks
CATALOG_KEYWORDS = [
    'list', 'products', 'services', 'machines', 'equipment', 'all',
    'offer', 'catalog', 'range', 'portfolio', 'solutions', 'what do you',
    'what does', 'what are', 'tell me about', 'overview', 'summary',
    'types of', 'kinds of', 'categories', 'everything'
]


class RAGEngine:
    """
    Vector-based RAG using Ollama embeddings + numpy vector store.
    
    v2 features:
    - Metadata-aware chunks (url, title, section per chunk)
    - Catalog-aware retrieval (more chunks for "list all products" queries)
    - Playwright-powered scraping for JS-rendered pages
    
    Usage:
        rag = RAGEngine()
        rag.index_website("https://example.com")
        context = rag.retrieve("What products do you sell?")
    """
    
    def __init__(self, 
                 db_path: str = None,
                 embedding_model: str = "nomic-embed-text"):
        
        if db_path is None:
            db_path = str(Path(__file__).parent / "rag_database")
        
        self.db_path = db_path
        self.embedding_model = embedding_model
        self.scraper = WebScraper()
        self.store = VectorStore(db_path)
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding vector from Ollama."""
        response = ollama.embeddings(model=self.embedding_model, prompt=text)
        return response['embedding']
    
    def _get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts."""
        results = []
        for text in texts:
            response = ollama.embeddings(model=self.embedding_model, prompt=text)
            results.append(response['embedding'])
        return results
    
    def _is_catalog_query(self, query: str) -> bool:
        """Detect if query is asking for a list/catalog of items.
        
        Excludes spec-based queries like 'which machines handle 300mm?'
        that mention specific technical attributes.
        """
        query_lower = query.lower()
        
        # Must match at least one catalog keyword
        if not any(kw in query_lower for kw in CATALOG_KEYWORDS):
            return False
        
        # If the query contains specific technical specs, it's a spec query
        # not a catalog query (e.g., "which machines handle 300mm wafers?")
        SPEC_INDICATORS = re.compile(
            r'\b\d+\s*mm\b|\b\d+\s*inch|\b\d+\s*kg\b|\b\d+\s*uph\b|'
            r'\bcan\s+handle\b|\bsupport\b|\bcapable\b|\bcompatible\b|'
            r'\bhandle\b|\bspecification|\bspec\b|\bfeature|\bcapacity|'
            r'\b\d+\s*kva\b|\b\d+\s*um\b|\btemperature\b|\bvoltage\b|'
            r'\bwafer\s+size|\bring\s+size',
            re.IGNORECASE
        )
        if SPEC_INDICATORS.search(query_lower):
            return False
        
        return True
    
    def get_stats(self) -> Dict:
        """Get current database statistics."""
        return {
            "total_chunks": self.store.count(),
            "sources": self.store.get_sources(),
            "db_path": self.db_path,
            "embedding_model": self.embedding_model
        }
    
    def clear(self):
        """Clear all indexed data."""
        self.store.clear()
        self.scraper.visited.clear()
        print("✓ RAG database cleared")
    
    def index_text(self, text: str, source: str = "manual", progress_callback=None):
        """Index raw text content. Chunks → embeds → stores."""
        print(f"📄 Indexing text from: {source}")
        
        metadata = {"url": "", "title": source, "section": ""}
        chunks = chunk_text(text, metadata=metadata)
        
        if not chunks:
            print("  ⚠️ No usable text chunks found")
            return
        
        self._store_chunks(chunks, source, progress_callback)
    
    def index_file(self, file_path: str, progress_callback=None):
        """Index a text file.
        
        If the file uses '---' separators between entries, each entry
        becomes its own chunk with proper title/section metadata.
        Lines starting with '### SECTION:' set the section context.
        Otherwise falls back to generic chunking.
        """
        path = Path(file_path)
        if not path.exists():
            print(f"  ✗ File not found: {file_path}")
            return
        
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Check if file uses --- separators (curated training data format)
        if '\n---\n' in text or text.strip().endswith('---'):
            self._index_structured_file(text, source=str(path.name),
                                        progress_callback=progress_callback)
        else:
            self.index_text(text, source=str(path.name),
                            progress_callback=progress_callback)
    
    def _index_structured_file(self, text: str, source: str = "manual",
                                progress_callback=None):
        """Index a file that uses --- separators between entries.
        
        Each block between --- lines becomes ONE chunk, preserving
        title-to-content connections. ### SECTION: lines set category context.
        """
        print(f"📄 Indexing structured file: {source}")
        
        # Split on --- separator lines
        blocks = re.split(r'\n-{3,}\n', text)
        
        current_section = ""
        chunks = []
        
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            
            # Check for ### SECTION: header
            lines = block.split('\n')
            remaining_lines = []
            for line in lines:
                section_match = re.match(r'^###\s*SECTION:\s*(.+?)\s*###?\s*$', line)
                if section_match:
                    current_section = section_match.group(1).strip()
                else:
                    remaining_lines.append(line)
            
            # After extracting section headers, get the content
            content = '\n'.join(remaining_lines).strip()
            if not content or len(content) < 30:
                continue
            
            # First non-empty line is the title
            title = ""
            for line in remaining_lines:
                line = line.strip()
                if line:
                    title = line
                    break
            
            # Extract URL if present
            url = ""
            url_match = re.search(r'(?:Product Page|Page|URL):\s*(https?://\S+)', content)
            if url_match:
                url = url_match.group(1)
            
            chunk = {
                "text": content,
                "metadata": {
                    "url": url,
                    "title": title,
                    "section": current_section
                }
            }
            chunks.append(chunk)
        
        if not chunks:
            print("  ⚠️ No usable entries found")
            return
        
        print(f"  Found {len(chunks)} entries (separated by ---)")
        self._store_chunks(chunks, source, progress_callback)
        print(f"  ✓ Stored {len(chunks)} chunks from {source}")
    
    def index_website(self, url: str, max_pages: int = 999, progress_callback=None):
        """
        Scrape a website and index all content with metadata.
        Main method for building a knowledge base from a URL.
        """
        print(f"\n{'='*60}")
        print(f"🌐 Indexing website: {url}")
        if HAS_PLAYWRIGHT:
            print(f"   Using: Playwright (JS rendering enabled)")
        else:
            print(f"   Using: requests (install playwright for JS rendering)")
        print(f"{'='*60}")
        
        pages = self.scraper.discover_and_scrape(url, max_pages=max_pages,
                                                  progress_callback=progress_callback)
        
        if not pages:
            print("✗ No pages scraped")
            return
        
        total_chunks = 0
        for i, page in enumerate(pages):
            if not page.get("content"):
                continue
            
            page_url = page["url"]
            page_title = page["title"]
            
            if progress_callback:
                progress_callback(f"⏳ Embedding page {i+1}/{len(pages)}: {page_title[:40]}...")
            
            # Use segments for metadata-aware chunking
            segments = page.get("segments", [])
            
            if segments:
                # Chunk each segment with its section metadata
                for segment in segments:
                    meta = {
                        "url": page_url,
                        "title": page_title,
                        "section": segment.get("section", "")
                    }
                    seg_chunks = chunk_text(segment["text"], metadata=meta)
                    if seg_chunks:
                        self._store_chunks(seg_chunks, source=page_url)
                        total_chunks += len(seg_chunks)
            else:
                # Fallback: chunk the full content
                full_text = f"Page: {page_title}\nURL: {page_url}\n\n{page['content']}"
                meta = {"url": page_url, "title": page_title, "section": ""}
                chunks = chunk_text(full_text, metadata=meta)
                if chunks:
                    self._store_chunks(chunks, source=page_url)
                    total_chunks += len(chunks)
        
        print(f"\n✓ Indexed {total_chunks} chunks from {len(pages)} pages")
        print(f"  Database now has {self.store.count()} total chunks")
    
    def _store_chunks(self, chunks: List[Dict], source: str, progress_callback=None):
        """Embed and store metadata-aware chunks, skipping duplicates."""
        # FIX 4: Metadata-aware deduplication
        # Allows the same product text to exist in multiple contexts
        existing_keys = set()
        for doc in self.store.documents:
            key = (
                doc.get("text", "")[:80],
                doc.get("section", ""),
                doc.get("url", "")
            )
            existing_keys.add(key)
        
        unique_chunks = []
        for c in chunks:
            meta = c.get("metadata", {})
            text_key = (
                c["text"][:80],
                meta.get("section", c.get("section", "")),
                meta.get("url", c.get("url", source))
            )
            if text_key not in existing_keys:
                unique_chunks.append(c)
                existing_keys.add(text_key)
        
        if not unique_chunks:
            print(f"  ⏩ All {len(chunks)} chunks are duplicates, skipping")
            return
        
        if len(unique_chunks) < len(chunks):
            print(f"  Embedding {len(unique_chunks)} chunks (skipped {len(chunks) - len(unique_chunks)} duplicates)...")
        else:
            print(f"  Embedding {len(unique_chunks)} chunks...")
        
        try:
            # FIX 6: Embed title + section INTO the text for embedding
            # This makes product identifiers (UDM100, EWS300, etc.) searchable
            # even when the body text never mentions the model name.
            # The stored "text" stays clean for display; only the embedding input is enriched.
            enriched_texts = []
            for c in unique_chunks:
                meta = c.get("metadata", {})
                title = meta.get("title", c.get("title", ""))
                section = meta.get("section", c.get("section", ""))
                raw_text = c["text"]
                
                parts = []
                if title:
                    parts.append(f"Product: {title}")
                if section and section != title:
                    parts.append(f"Category: {section}")
                parts.append(raw_text)
                
                enriched_texts.append("\n".join(parts))
            
            embeddings = self._get_embeddings_batch(enriched_texts)
        except Exception as e:
            print(f"  ✗ Embedding error: {e}")
            print(f"  Make sure '{self.embedding_model}' is pulled: ollama pull {self.embedding_model}")
            return
        
        # Build storage docs with metadata (stored text stays clean/original)
        docs = []
        for chunk in unique_chunks:
            meta = chunk.get("metadata", {})
            docs.append({
                "text": chunk["text"],
                "source": source,
                "url": meta.get("url", ""),
                "title": meta.get("title", ""),
                "section": meta.get("section", "")
            })
        
        self.store.add(docs, embeddings)
        print(f"  ✓ Stored {len(unique_chunks)} chunks from {source}")
    
    def _extract_product_identifiers(self, query: str) -> List[str]:
        """
        Extract product model identifiers from a query.
        Matches patterns like: UDM100, EWS300, EDS15, ELS3600, ETS5000, TS201, EMS10
        Also matches specific product names mentioned in titles.
        """
        # Pattern: uppercase letters + optional space + digits (model codes)
        codes = re.findall(r'\b([A-Z]{2,}[\s-]?\d{2,}[A-Z]?)\b', query.upper())
        # Also try to match known product name fragments from titles in the store
        query_upper = query.upper()
        known_ids = set()
        for doc in self.store.documents:
            title = doc.get('title', '')
            # Extract the product part before " – ESTEK"
            if '–' in title:
                product_name = title.split('–')[0].strip()
                if product_name and len(product_name) > 2:
                    if product_name.upper() in query_upper:
                        known_ids.add(product_name)
        
        all_ids = list(set(codes) | known_ids)
        return all_ids
    
    def _inject_keyword_matches(self, results: List[Dict], query: str,
                                 query_embedding: List[float]) -> List[Dict]:
        """
        Scan ALL stored chunks for title/text keyword matches against the query.
        Injects any matching chunks not already in results, with a score boost.
        This ensures queries like "Clean Dice", "contact", "SRC Socket" find
        their chunks even when vector similarity fails.
        """
        # Extract significant query words (3+ chars, skip stop words)
        stop_words = {'what', 'which', 'where', 'when', 'who', 'how', 'does',
                      'did', 'the', 'and', 'for', 'are', 'but', 'not', 'you',
                      'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out',
                      'has', 'have', 'been', 'this', 'that', 'with', 'they',
                      'from', 'about', 'tell', 'more', 'some', 'than', 'them',
                      'its', 'into', 'also', 'offer', 'sell', 'provide',
                      'estechs', 'estek', 'group', 'company'}
        
        query_words = [w for w in re.findall(r'\b\w+\b', query.lower())
                       if len(w) >= 3 and w not in stop_words]
        
        if not query_words:
            return results
        
        # Also extract multi-word phrases (bigrams) from the query
        all_words = re.findall(r'\b\w+\b', query.lower())
        bigrams = []
        for i in range(len(all_words) - 1):
            bigram = f"{all_words[i]} {all_words[i+1]}"
            if all_words[i] not in stop_words or all_words[i+1] not in stop_words:
                bigrams.append(bigram)
        
        existing_texts = set(r["text"][:100] for r in results)
        injected = []
        
        def _word_in_text(word, text):
            """Check if word exists as a whole word (not substring) in text."""
            return bool(re.search(r'\b' + re.escape(word) + r'\b', text))
        
        for i, doc in enumerate(self.store.documents):
            text_key = doc.get("text", "")[:100]
            if text_key in existing_texts:
                # Already in results — boost for title AND text body matches
                for r in results:
                    if r["text"][:100] == text_key:
                        title_lower = doc.get("title", "").lower()
                        text_lower = doc.get("text", "").lower()
                        # Boost for bigram match in title (e.g., "clean dice")
                        for bigram in bigrams:
                            if bigram in title_lower:
                                r["score"] += 0.35
                        # Boost for single keyword match in title
                        for word in query_words:
                            if _word_in_text(word, title_lower) and len(word) >= 4:
                                r["score"] += 0.15
                        # Boost for keyword matches in text body (smaller boost)
                        text_kw_matches = sum(1 for w in query_words
                                             if _word_in_text(w, text_lower) and len(w) >= 4)
                        if text_kw_matches >= 2:
                            r["score"] += text_kw_matches * 0.08
                        break
                continue
            
            title_lower = doc.get("title", "").lower()
            text_lower = doc.get("text", "").lower()
            
            # Check for bigram matches first (strongest signal)
            bigram_match = any(bg in title_lower for bg in bigrams)
            
            # Check for keyword matches in title (whole word)
            title_word_matches = sum(1 for w in query_words
                                     if _word_in_text(w, title_lower) and len(w) >= 4)
            
            # Check for keyword matches in text body (whole word)
            text_word_matches = sum(1 for w in query_words
                                    if _word_in_text(w, text_lower) and len(w) >= 4)
            
            # Inject if good match found
            if bigram_match or title_word_matches >= 1 or text_word_matches >= 2:
                # Compute actual cosine similarity
                if self.store.embeddings is not None:
                    doc_vec = self.store.embeddings[i]
                    qvec = np.array(query_embedding, dtype=np.float32)
                    norm = np.linalg.norm(doc_vec) * np.linalg.norm(qvec)
                    norm = max(norm, 1e-10)
                    score = float(np.dot(doc_vec, qvec) / norm)
                else:
                    score = 0.25
                
                # Apply boost
                boost = 0.0
                if bigram_match:
                    boost += 0.40
                boost += title_word_matches * 0.20
                boost += text_word_matches * 0.05
                
                injected.append({
                    "text": doc.get("text", ""),
                    "source": doc.get("source", ""),
                    "title": doc.get("title", ""),
                    "section": doc.get("section", ""),
                    "url": doc.get("url", ""),
                    "score": score + boost
                })
                existing_texts.add(text_key)
        
        all_results = results + injected
        all_results.sort(key=lambda x: x["score"], reverse=True)
        return all_results
    
    def _keyword_boost_results(self, results: List[Dict], identifiers: List[str],
                                query_embedding: List[float] = None) -> List[Dict]:
        """
        Hybrid retrieval: boost chunks that contain product identifiers
        in their title, text, or section. Also injects keyword-matched chunks
        from the FULL document store that may not be in the vector top-k.
        This ensures "What is UDM100?" returns UDM100 chunks even if they
        rank low in raw cosine similarity.
        """
        if not identifiers:
            return results
        
        # Phase 1: Find ALL keyword-matched chunks from the full store
        # that aren't already in the vector results
        existing_texts = set(r["text"][:100] for r in results)
        keyword_matches = []
        
        for i, doc in enumerate(self.store.documents):
            text_key = doc.get("text", "")[:100]
            if text_key in existing_texts:
                continue  # Already in results
            
            title_upper = doc.get("title", "").upper()
            text_upper = doc.get("text", "").upper()
            section_upper = doc.get("section", "").upper()
            
            matched = False
            for pid in identifiers:
                pid_upper = pid.upper()
                if pid_upper in title_upper or pid_upper in text_upper or pid_upper in section_upper:
                    matched = True
                    break
            
            if matched:
                # Compute actual cosine similarity for this chunk
                if query_embedding is not None and self.store.embeddings is not None:
                    doc_vec = self.store.embeddings[i]
                    norm = np.linalg.norm(doc_vec) * np.linalg.norm(np.array(query_embedding))
                    norm = max(norm, 1e-10)
                    score = float(np.dot(doc_vec, np.array(query_embedding)) / norm)
                else:
                    score = 0.25  # Default score for keyword-only matches
                
                keyword_matches.append({
                    "text": doc.get("text", ""),
                    "source": doc.get("source", ""),
                    "title": doc.get("title", ""),
                    "section": doc.get("section", ""),
                    "url": doc.get("url", ""),
                    "score": score
                })
                existing_texts.add(text_key)
        
        # Merge keyword matches into results
        all_results = results + keyword_matches
        
        # Phase 2: Apply boost based on keyword match
        boosted = []
        for r in all_results:
            boost = 0.0
            text_upper = r["text"].upper()
            title_upper = r.get("title", "").upper()
            section_upper = r.get("section", "").upper()
            
            for pid in identifiers:
                pid_upper = pid.upper()
                # Title match is strongest signal (the page IS about this product)
                if pid_upper in title_upper:
                    boost += 0.35
                # Text mention
                if pid_upper in text_upper:
                    boost += 0.15
                # Section mention
                if pid_upper in section_upper:
                    boost += 0.10
            
            boosted.append({**r, "score": r["score"] + boost})
        
        boosted.sort(key=lambda x: x["score"], reverse=True)
        return boosted
    
    def _rerank_catalog_results(self, results: List[Dict]) -> List[Dict]:
        """
        FIX 2: Two-stage retrieval — re-rank results for catalog queries.
        Strongly prefer overview/listing chunks, then product section chunks.
        """
        PRODUCT_SECTION_PATTERNS = re.compile(
            r'product|machine|equipment|service|solution|material|'
            r'automation|system|offering|portfolio|capability|feature',
            re.IGNORECASE
        )
        
        # Overview/listing chunks should always come first for catalog queries
        OVERVIEW_PATTERNS = re.compile(
            r'overview|lineup|product list|categories|offers the following|'
            r'organized into|core business',
            re.IGNORECASE
        )
        
        scored = []
        for r in results:
            boost = 0.0
            text = r["text"]
            title = r.get("title", "")
            section = r.get("section", "")
            
            # Strongly boost overview/listing chunks (they summarize all products)
            if OVERVIEW_PATTERNS.search(title) or OVERVIEW_PATTERNS.search(text[:200]):
                boost += 0.50
            
            # Prefer chunks from product/service sections
            if section and PRODUCT_SECTION_PATTERNS.search(section):
                boost += 0.10
            
            # Prefer short, entity-like chunks (< 120 chars are likely atomic items)
            if len(text) < 120:
                boost += 0.08
            elif len(text) < 250:
                boost += 0.04
            
            # Prefer noun-like structure (starts with capital, no verbs at start)
            if text and text[0].isupper() and ':' in text[:60]:
                boost += 0.05  # "Heading: Product Name" pattern
            
            scored.append({**r, "_reranked_score": r["score"] + boost})
        
        scored.sort(key=lambda x: x["_reranked_score"], reverse=True)
        return scored
    
    def retrieve(self, query: str, top_k: int = 5) -> str:
        """
        Find the most relevant chunks for a query.
        Auto-detects catalog queries and uses two-stage retrieval.
        Uses hybrid keyword+vector search for product identifier queries.
        Returns formatted context string ready for the prompt.
        """
        if self.store.count() == 0:
            return ""
        
        is_catalog = self._is_catalog_query(query)
        product_ids = self._extract_product_identifiers(query)
        
        # FIX 2 & 3: Broader retrieval for catalog queries
        # Also widen search for product-specific queries so the right chunk
        # is in the candidate set before keyword boosting
        if is_catalog:
            search_k = max(top_k, 40)
            min_score = 0.15
        elif product_ids:
            search_k = max(top_k, 20)  # Wider net for product lookups
            min_score = 0.2
        else:
            search_k = top_k
            min_score = 0.3
        
        try:
            query_embedding = self._get_embedding(query)
        except Exception as e:
            print(f"RAG embedding error: {e}")
            return ""
        
        results = self.store.search(query_embedding, top_k=search_k)
        
        if not results:
            return ""
        
        # Hybrid retrieval: keyword-boost for product identifiers
        if product_ids:
            results = self._keyword_boost_results(results, product_ids, query_embedding)
        
        # FIX 2: Stage 2 — re-rank for catalog queries
        if is_catalog:
            results = self._rerank_catalog_results(results)
        
        context_parts = []
        seen = set()
        
        for result in results:
            if result["score"] < min_score:
                continue
            
            chunk_key = result["text"][:100]
            if chunk_key in seen:
                continue
            seen.add(chunk_key)
            
            # Format with metadata for better context
            header = ""
            if result.get("title"):
                header += f"[{result['title']}]"
            if result.get("section"):
                header += f" > {result['section']}"
            
            if header:
                context_parts.append(f"{header}\n{result['text']}")
            else:
                context_parts.append(result["text"])
        
        return "\n\n---\n\n".join(context_parts) if context_parts else ""
    
    def retrieve_with_sources(self, query: str, top_k: int = 5) -> Tuple[str, List[str]]:
        """Like retrieve(), but also returns source URLs/names."""
        if self.store.count() == 0:
            return "", []
        
        is_catalog = self._is_catalog_query(query)
        product_ids = self._extract_product_identifiers(query)
        
        # FIX 2 & 3: Broader retrieval + lower threshold for catalog queries
        if is_catalog:
            search_k = max(top_k, 40)
            min_score = 0.15
        elif product_ids:
            search_k = max(top_k, 20)
            min_score = 0.2
        else:
            search_k = top_k
            min_score = 0.3
        
        try:
            query_embedding = self._get_embedding(query)
        except Exception as e:
            print(f"RAG embedding error: {e}")
            return "", []
        
        results = self.store.search(query_embedding, top_k=search_k)
        
        if not results:
            return "", []
        
        # Always inject title-keyword matches from full store
        # This ensures "Clean Dice", "contact", "SRC Socket" etc. find their chunks
        results = self._inject_keyword_matches(results, query, query_embedding)
        
        # Hybrid retrieval: keyword-boost for product identifiers
        if product_ids:
            results = self._keyword_boost_results(results, product_ids, query_embedding)
        
        # FIX 2: Stage 2 — re-rank for catalog queries
        if is_catalog:
            results = self._rerank_catalog_results(results)
        
        # --- Deduplicate & build context with size cap ---
        # Catalog queries need more space to list all products
        MAX_CONTEXT_CHARS = 3500 if is_catalog else 2500
        
        context_parts = []
        used_sources = []
        accepted_texts = []  # For overlap checking
        total_chars = 0
        
        for result in results:
            if result["score"] < min_score:
                continue
            
            text = result["text"].strip()
            if not text:
                continue
            
            # Skip if this chunk heavily overlaps an already-accepted chunk
            if self._is_duplicate_chunk(text, accepted_texts):
                continue
            
            # Format with metadata
            header = ""
            if result.get("title"):
                header += f"[{result['title']}]"
            if result.get("section"):
                header += f" > {result['section']}"
            
            formatted = f"{header}\n{text}" if header else text
            
            # Check context size cap
            entry_len = len(formatted) + 5  # +5 for separator
            if total_chars + entry_len > MAX_CONTEXT_CHARS and context_parts:
                break  # Already have some context; stop adding
            
            context_parts.append(formatted)
            accepted_texts.append(text)
            total_chars += entry_len
            
            src = result.get("source", "")
            if src and src not in used_sources:
                used_sources.append(src)
        
        context = "\n\n---\n\n".join(context_parts) if context_parts else ""
        return context, used_sources
    
    @staticmethod
    def _is_duplicate_chunk(new_text: str, accepted: list, threshold: float = 0.55) -> bool:
        """Check if new_text overlaps significantly with any accepted chunk."""
        new_words = set(new_text.lower().split())
        if not new_words:
            return True
        for existing in accepted:
            existing_words = set(existing.lower().split())
            if not existing_words:
                continue
            overlap = len(new_words & existing_words)
            smaller = min(len(new_words), len(existing_words))
            if smaller > 0 and overlap / smaller > threshold:
                return True
        return False


# ---------------------------------------------------------------------------
# CLI for testing / manual indexing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    
    rag = RAGEngine()
    
    if len(sys.argv) < 2:
        print("RAG Engine - Usage:")
        print("  python rag_engine.py index-url <URL> [max_pages]")
        print("  python rag_engine.py index-file <path>")
        print("  python rag_engine.py query <question>")
        print("  python rag_engine.py stats")
        print("  python rag_engine.py clear")
        sys.exit(0)
    
    cmd = sys.argv[1]
    
    if cmd == "index-url" and len(sys.argv) >= 3:
        url = sys.argv[2]
        max_pages = int(sys.argv[3]) if len(sys.argv) > 3 else 999
        rag.index_website(url, max_pages=max_pages)
        
    elif cmd == "index-file" and len(sys.argv) >= 3:
        rag.index_file(sys.argv[2])
        
    elif cmd == "query" and len(sys.argv) >= 3:
        query = " ".join(sys.argv[2:])
        context, sources = rag.retrieve_with_sources(query)
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        if context:
            print(f"\nRetrieved context ({len(sources)} sources):")
            for s in sources:
                print(f"  - {s}")
            print(f"\n{context}")
        else:
            print("No relevant context found.")
    
    elif cmd == "stats":
        stats = rag.get_stats()
        print(f"RAG Database Stats:")
        print(f"  Chunks: {stats['total_chunks']}")
        print(f"  Sources: {len(stats['sources'])}")
        for s in stats['sources']:
            print(f"    - {s}")
        print(f"  Path: {stats['db_path']}")
        print(f"  Model: {stats['embedding_model']}")
    
    elif cmd == "clear":
        rag.clear()
    
    else:
        print(f"Unknown command: {cmd}")
