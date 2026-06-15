"""Download & parse Australian Federal Court cases (UCI dataset, CC BY 4.0)."""
import os, sys, json, random, zipfile, shutil, re
from pathlib import Path
from collections import defaultdict
from lxml import etree
from tqdm import tqdm

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "australian_cases"
OUTPUT_DIR = BASE_DIR / "outputs"
ZIP_PATH = DATA_DIR / "legal_case_reports.zip"
EXTRACT_DIR = DATA_DIR / "extracted"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Download
if not ZIP_PATH.exists():
    import urllib.request
    url = "https://archive.ics.uci.edu/static/public/239/legal+case+reports.zip"
    print(f"📥 Downloading {url} ...")
    urllib.request.urlretrieve(url, ZIP_PATH)
    print(f"✅ Downloaded ({ZIP_PATH.stat().st_size / 1024 / 1024:.1f} MB)")
else:
    print(f"📦 ZIP already exists ({ZIP_PATH.stat().st_size / 1024 / 1024:.1f} MB)")

# 2. Extract
if not EXTRACT_DIR.exists():
    EXTRACT_DIR.mkdir(parents=True)
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(EXTRACT_DIR)
    print(f"✅ Extracted to {EXTRACT_DIR}")
else:
    print(f"📂 Already extracted")

# 3. Parse XML → structured case objects
FULLTEXT_DIR = EXTRACT_DIR / "corpus" / "fulltext"
CITATIONS_DIR = EXTRACT_DIR / "corpus" / "citations_class"

cases = []
citation_graph = defaultdict(list)  # case_name -> [cited_case_names]

def fix_malformed_xml(content):
    """Fix "attr=value" → attr="value" in malformed XML attributes."""
    content = re.sub(r'(\s+)"(\w+)=([^"]+)"', r'\1\2="\3"', content)
    return content

def clean_html_entities(text):
    """Replace HTML entities before XML parsing."""
    import html
    replacements = {
        '&eacute;': 'é', '&mdash;': '—', '&ndash;': '–',
        '&lsquo;': "'", '&rsquo;': "'", '&ldquo;': '"', '&rdquo;': '"',
        '&hellip;': '…', '&agrave;': 'à', '&egrave;': 'è',
        '&ocirc;': 'ô', '&uuml;': 'ü', '&auml;': 'ä',
        '&ouml;': 'ö', '&Acirc;': 'Â', '&Eacute;': 'É',
        '&ecirc;': 'ê', '&icirc;': 'î', '&ucirc;': 'û',
        '&frac14;': '¼', '&frac12;': '½', '&frac34;': '¾',
        '&sect;': '§', '&para;': '¶', '&deg;': '°',
        '&micro;': 'µ', '&plusmn;': '±', '&sup1;': '¹',
        '&sup2;': '²', '&sup3;': '³', '&copy;': '©',
        '&reg;': '®', '&trade;': '™', '&euro;': '€',
        '&pound;': '£', '&yen;': '¥', '&nbsp;': ' ',
        '&amp;': '&', '&lt;': '<', '&gt;': '>',
        '&quot;': '"', '&apos;': "'",
    }
    for entity, replacement in replacements.items():
        text = text.replace(entity, replacement)
    text = re.sub(r'&[a-zA-Z]+;', ' ', text)
    return text

xml_files = sorted(FULLTEXT_DIR.glob("*.xml"))
print(f"\n🔍 Parsing {len(xml_files)} XML case files...")

parse_errors = 0
for xml_path in tqdm(xml_files[:500]):
    try:
        raw = xml_path.read_text(encoding='utf-8', errors='replace')
        fixed = fix_malformed_xml(raw)
        fixed = clean_html_entities(fixed)
        tree = etree.fromstring(fixed.encode('utf-8'))
        root = tree

        name_el = root.find('name')
        catchwords_el = root.find('catchphrases')
        sentences_el = root.find('sentences')

        case_name = name_el.text.strip() if name_el is not None and name_el.text else xml_path.stem
        case_name = case_name.replace('  ', ' ').strip()

        full_text = ""
        if sentences_el is not None:
            paragraphs = []
            for s in sentences_el.findall('sentence'):
                text = (s.text or '').strip()
                if text:
                    paragraphs.append(text)
            full_text = " ".join(paragraphs)

        if len(full_text) < 200:
            continue

        catchwords = ""
        if catchwords_el is not None:
            phrases = []
            for c in catchwords_el.findall('catchphrase'):
                t = (c.text or '').strip()
                if t:
                    phrases.append(t)
            catchwords = "; ".join(phrases)

        date_match = re.search(r'\[(\d{4})\]', case_name)
        case_date = date_match.group(1) if date_match else ''

        citations = []
        citation_file = CITATIONS_DIR / f"{xml_path.stem}.xml"
        if citation_file.exists():
            try:
                raw_cit = citation_file.read_text(encoding='utf-8', errors='replace')
                fixed_cit = fix_malformed_xml(raw_cit)
                fixed_cit = clean_html_entities(fixed_cit)
                cit_tree = etree.fromstring(fixed_cit.encode('utf-8'))
                for cit in cit_tree.findall('.//citation'):
                    tocase_el = cit.find('tocase')
                    class_el = cit.find('class')
                    cited_case = tocase_el.text.strip() if tocase_el is not None and tocase_el.text else ''
                    cit_class = class_el.text.strip() if class_el is not None and class_el.text else ''
                    if cited_case:
                        citations.append({
                            'case': cited_case,
                            'class': cit_class
                        })
                        citation_graph[case_name].append(cited_case)
            except Exception:
                pass

        cases.append({
            'id': xml_path.stem,
            'name': case_name,
            'date': case_date,
            'catchwords': catchwords,
            'text': full_text,
            'text_length': len(full_text),
            'citations': citations,
            'citation_count': len(citations),
        })
    except Exception as e:
        parse_errors += 1

print(f"\n✅ Parsed {len(cases)} valid cases ({parse_errors} parse errors skipped)")

# 4. Select 200 cases with rich citation graphs
cited_by = defaultdict(list)
for name, cited_list in citation_graph.items():
    for cited in cited_list:
        cited_by[cited].append(name)

case_scores = {}
for c in cases:
    name = c['name']
    score = len(citation_graph.get(name, [])) + len(cited_by.get(name, []))
    case_scores[c['id']] = score

cases.sort(key=lambda c: case_scores.get(c['id'], 0), reverse=True)
selected = cases[:200]


leaf_cases = [c for c in cases if case_scores.get(c['id'], 0) == 0]
selected = selected[:180] + random.Random(42).sample(leaf_cases, min(20, len(leaf_cases)))

print(f"📊 Selected {len(selected)} cases:")
print(f"   - Average text length: {sum(c['text_length'] for c in selected)/len(selected):.0f} chars")
print(f"   - Average citations per case: {sum(c['citation_count'] for c in selected)/len(selected):.1f}")
print(f"   - Citation graph edges: {sum(len(citation_graph.get(c['name'],[])) for c in selected)}")

# 5. Chunk documents
def chunk_text(text, max_words=300, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + max_words
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += max_words - overlap
    return chunks

all_chunks = []
for case in selected:
    chunks = chunk_text(case['text'])
    for i, chunk in enumerate(chunks):
        all_chunks.append({
            'case_id': case['id'],
            'case_name': case['name'],
            'case_date': case['date'],
            'catchwords': case['catchwords'],
            'chunk_id': i,
            'text': chunk,
            'citations': [c['case'] for c in case['citations']],
        })

print(f"📝 Created {len(all_chunks)} chunks (avg {len(all_chunks)/len(selected):.0f} per case)")

# 6. Save
with open(OUTPUT_DIR / "selected_cases.json", "w") as f:
    json.dump(selected, f, indent=2, ensure_ascii=False)
with open(OUTPUT_DIR / "all_chunks.json", "w") as f:
    json.dump(all_chunks, f, indent=2, ensure_ascii=False)
with open(OUTPUT_DIR / "citation_graph.json", "w") as f:
    json.dump(dict(citation_graph), f, indent=2, ensure_ascii=False)

print(f"\n💾 Saved to {OUTPUT_DIR}/")
print(f"   - selected_cases.json ({len(selected)} cases)")
print(f"   - all_chunks.json ({len(all_chunks)} chunks)")
print(f"   - citation_graph.json")
print("\n✅ Data preparation complete!")
