# AI Contextual RAG Ingestion & Retrieval Arbitration

![Eval Score](https://img.shields.io/badge/Eval-31%2F40-brightgreen?style=for-the-badge&logo=openai)
![Accuracy](https://img.shields.io/badge/Accuracy-85--90%25-blue?style=for-the-badge)
![Cost](https://img.shields.io/badge/Cost-~%240.25%2Frun-orange?style=for-the-badge)
![Tech Stack](https://img.shields.io/badge/Stack-n8n%20%7C%20OpenAI%20%7C%20Pinecone-purple?style=for-the-badge)
![Competition](https://img.shields.io/badge/Agentic%20Arena-2025-yellow?style=for-the-badge)

### 🏆 This project **won** in the **[n8n Agentic Arena RAG Community Competition](https://community.n8n.io/t/agentic-arena-community-contest-10k-in-prizes/184246)** held on *9th of Sep. 2025*! 
<details>
<summary><em>Click here to see the drip</em>🔥</summary>
<br>
<b>Limited edition Agentic Arena T-Shirt and Stickers prize from the n8n team:</b>
  
![IMG_2985](https://github.com/user-attachments/assets/bd4a4809-54d0-4b3c-82ee-8d04ebdbb14c)

<br>
<b>Small snippet of my submission video to the judges:</b>

https://github.com/user-attachments/assets/e72d3819-24ab-4502-96ec-f7f712af687b

</details>

<img width="1308" height="661" alt="image" src="https://github.com/user-attachments/assets/219534c6-d31e-4103-9343-3b011a99dc9e" />

**End-to-end, production-grade RAG pipeline:**  
An applied build of **Contextual Retrieval** for documents that combining recursive ingestion, subject tagging, and Pinecone embeddings with an agent that arbitrates multiple retrieval strategies. In addition to a Postgres audit log for traceability.

This project is inspired by [Anthropic’s *Contextual Retrieval*](https://www.anthropic.com/news/contextual-retrieval) paper, which points out that: 
>*“traditional RAG solutions remove context when encoding information, which often results in the system failing to retrieve the relevant information from the knowledge base.”* As a remedy, Anthropic proposes *“prepending chunk-specific explanatory context … before embedding (‘Contextual Embeddings’) and creating the BM25 index (‘Contextual BM25’).”*

They demonstrate that combining those techniques can reduce failed retrievals by ~49%.

<p align="center">
  <img src="https://github.com/user-attachments/assets/78aaf5b6-fbbd-4ee8-811e-76cc2bf2eb4c" width="90%" />
</p>


By layering recursive splitting, subject classification, and contextual tagging before embeddings, this system improves retrieval accuracy while remaining lightweight and orchestration-friendly.
While Anthropic explores external rerankers such as [*Cohere*](https://cohere.com/rerank), I've implemented a `customReranker` that scores and reranks the top-20 Pinecone results by combining cosine similarity, token overlap, Jaccard similarity, bigram hits, and metadata boosts ultimately selecting the top-12 passages for context (weights adjustable).


## ✨ Highlights
<ul>
<li><code>recursiveTextsplitter</code> with <b>section headers + line ranges</b></li>
<li>LLM subject classifier <code>descriptorLLM</code> → flat <code>policySubject</code> (no nested JSON)</li>
<li><code>contextLLM</code> situates each chunk (<b>section / lines / what it means</b>)</li>
<li><code>sqlMerge</code> builds a compact <code>contextString</code> for embeddings (subject + doc + section + context + raw chunk)</li>
<li>Pinecone embeddings with <b>rich metadata</b> for precise filtering & citations</li>
<li><b>Two-stage retrieval:</b>
  <ul>
    <li>A.1. Pinecone retrieval (top-N, collapsed string) → <code>&lt;context_A&gt;</code></li>
    <li>A.2. Custom reranker (top-N, collapsed string) → <code>&lt;context_A&gt;</code></li>
    <li>B.1. RAG Agent Pinecone retrieval → <code>&lt;context_B&gt;</code></li>
    <li>B.2. RAG Agent compares <code>&lt;context_A&gt;</code> vs <code>&lt;context_B&gt;</code> (plus optional <i>think</i> tool usage) before answering</li>
    <li><b>Delimiter-aware prompting</b> (<code>---</code> between passages) boosts comprehension & token efficiency</li>
  </ul>
</li>
<li>Evaluation harness with <b>robust re-ranker</b> + guardrails for “not in corpus” questions</li>
</ul>

## Table of Contents

- [Contextual RAG Ingestion & Retrieval Arbitration](#ai-contextual-rag-ingestion--retrieval-arbitration)
- [Prerequisites & Environment](#prerequisites--environment)
- [1. Ingestion Pipeline](#1-ingestion-pipeline)
  - [1.1. File Input](#11-file-input-knowledgebase)
  - [1.2. Recursive Text Splitter](#12-recursive-text-splitter-context-stream)
  - [1.3. Context LLM](#13-context-llm-context-stream)
  - [1.4. Descriptor LLM](#14-descriptor-llm-description-stream)
  - [1.5. SQL Merger](#15-sql-merger-merge-context--description-streams)
  - [1.6. Pinecone Vector Store](#16-pinecone-vector-store)
- [2. Retrieval Pipeline](#2-retrieval-pipeline)
  - [2.1. Pinecone Retrieval](#21-pinecone-retrieval-context_a)
  - [2.2. Custom Reranker](#22-custom-reranker-context_a)
  - [2.3. RAG Agent Arbitration](#23-rag-agent-arbitration-context_b)
  - [2.4. Postgres Audit Trail](#24-postgres-audit-trail-context_b)
- [3. Evaluation](#3-evaluation)
  - [3.1. Evaluation Harness](#31-evaluation-harness)
  - [3.2. Evaluation Results](#32-evaluation-results)
  - [3.3. Evaluation Runs](#33-evaluation-runs)
- [4. Roadmap](#4-roadmap)
- [5. Limitations](#5-limitations)
- [6. Final Notes](#6-final-notes)
- [7. License](#7-license)


## Prerequisites & Environment

- Version `n8n@1.110.1` or latest  
- OpenAI API key (embeddings `text-embedding-3-small`)  
- Pinecone API key + Index (Metric: cosine; Dim matches your embedding model)  
- `OPENAI_API_KEY`  or an AI of your choice
- `PINECONE_API_KEY`, `PINECONE_ENV`, `PINECONE_INDEX`, `PINECONE_NAMESPACE`  
- `SUPABASE_HOST`, `SUPABASE_PORT`, `SUPABASE_DB`, `SUPABASE_USER` (Optional for Audit Trail)  
---
## 1. Ingestion Pipeline 

<p align="center">
  <img src="https://github.com/user-attachments/assets/a00469da-ed26-4e31-979a-d0bb3423ed0c" width="90%" />
  <br>
  <sub><i>Simplified</i></sub>
</p>

### **1.1. File Input** `[knowledgeBase]`
- **Extract from File** → outputs:  
  - The pipeline begins by connecting to **Google Drive**, where source documents (PDF, DOCX) are discovered and downloaded as binary data.  
  - That binary stream is passed into the `Extract from File` node, which parses the document body and metadata. The output provides:  
  - `json.text` → the full plain-text body of the document  
  - `json.info.Title` → document title (or filename as fallback)  
- This ensures every file enters the pipeline in a normalized text format for splitting, tagging, and embedding.
---
### **1.2. Recursive Text Splitter** `[Context Stream]`

- The `recursiveTextSplitter` splits text hierarchically (paragraphs → sentences → words) until each chunk is below the defined `chunk_size`
- Adds **overlap** between chunks to avoid cutting context mid-thought.
- Detects **section headers** (e.g. `1.2 Policy Requirement`) using regex and tags chunks with the most recent header.
- Tracks **line ranges** (`line_from`, `line_to`) so each chunk can be cited precisely later.
- The following parameters were used `chunk_size=1000`, `chunk_overlap=100`

```python
def recursive_split(text, chunk_size=1000, overlap=100):
    import re
    separators = ["\n\n", ".", " "]
    section_pattern = re.compile(r"^\d+(\.\d+)*\s+.*")

    def split_recursively(t, sep_idx=0):
        if len(t) <= chunk_size:
            return [t]
        if sep_idx >= len(separators):
            return [t[i:i+chunk_size] for i in range(0, len(t), chunk_size - overlap)]
        sep = separators[sep_idx]
        parts = t.split(sep)
        current, chunks = "", []
        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) > chunk_size:
                if current:
                    chunks.append(current)
                current = part
            else:
                current = candidate
        if current:
            chunks.append(current)
        final_chunks = []
        for c in chunks:
            if len(c) > chunk_size:
                final_chunks.extend(split_recursively(c, sep_idx + 1))
            else:
                final_chunks.append(c)
        return final_chunks

    raw_chunks = split_recursively(text)
    results, current_header, line_num = [], None, 1
    for c in raw_chunks:
        lines = c.split("\n")
        for l in lines:
            if section_pattern.match(l.strip()):
                current_header = l.strip()
                break
        results.append({
            "chunk": c.strip(),
            "sectionHeader": current_header if current_header else "Unknown",
            "line_from": line_num,
            "line_to": line_num + len(lines) - 1
        })
        line_num += len(lines)
    return results


# Extract metadata
doc_title = items[0]["json"].get("info", {}).get("Title")
if not doc_title:
    doc_title = items[0]["json"].get("fileName", "Unknown Document")

text = items[0]["json"].get("text", "")

if not text:
    return [{"json": {"error": "No text field found"}}]

chunks = recursive_split(text, chunk_size=1000, overlap=100)

return [
    {
        "json": {
            "chunkIndex": i,
            "chunk": c["chunk"],
            "sectionHeader": c["sectionHeader"],
            "line_from": c["line_from"],
            "line_to": c["line_to"],
            "documentTitle": doc_title
        }
    }
    for i, c in enumerate(chunks)
]
```
**Example Output:**
```Javascript
{
"chunkIndex": 0,
"chunk": "MoF Policy 010: Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor ... (rest of chunk)",
"sectionHeader": "1.1 Transaction Recording Standards",
"line_from": 1,
"line_to": 14,
"documentTitle": "MoF-policy-10"
},
```
---
### **1.3. Context LLM** `[Context Stream]`

- The **`contextLLM`** is enriches each chunk with situational metadata before embedding.
- While the recursive splitter preserves raw text boundaries, the Context LLM creates a *human-readable locator string* that tells the retriever (and later the RAG agent) the passage positioning in the overall document.
- The following parameters were used `model=gpt-3.5-turbo`, `temperature=0.1`, `top_p=1.0`
<br>


![System Prompt Badge](https://img.shields.io/badge/System%20Prompt%20-%20Deep%20Purple?style=for-the-badge&logo=openai&logoColor=white&color=6A0DAD)
> *You are a context-labeling assistant for a Retrieval-Augmented Generation (RAG) pipeline.*  
> *Your only task is to generate short, factual, retrieval-friendly context strings for text chunks.*  
> *Strict Rules:*
> - *Output only a single plain string. No lists, no JSON, no quotation marks.*  
> - *Always include the document title.*
> - *Always include the section number AND section title if available.*  
> - *Always include line ranges if provided. Format: "lines X–Y".*
> - *If line numbers are not available, output "lines unknown". Do not leave dangling dashes.*  
> - *If a chunk continues an earlier section, prefix with: "Continuation of Section [number/title] in [document title], lines X–Y, [short phrase]".*  
> - *If a chunk has no section header, prefix with: "Fragment from [document title], lines X–Y, [short phrase]".*  
> - *Keep the context ≤ 25 words. Focus on structural anchor + topic phrase.*  
> - *Do not speculate, summarize beyond one phrase, or add extra formatting.*
<br>

![User Prompt Badge](https://img.shields.io/badge/User%20Prompt%20-%20Deep%20Orange?style=for-the-badge&logo=openai&logoColor=white&color=FF5722)
> *<chunk> {{ $json.chunk }} </chunk>*
>
> *Metadata:*  
> - *Section: {{ $json.sectionHeader }}*  
> - *Document: {{ $json.documentTitle }}*  
> - *Lines: {{ $json.line_from }}–{{ $json.line_to }}*
> *Task:*  
> *Generate a short retrieval context in this exact format:*  
> - *"Section [number/title] in [document], lines [from]–[to], [short phrase]."*  
> - *Or "Continuation of Section [number/title] in [document], lines [from]–[to], [short phrase]."*  
> - *Or "Fragment from [document], lines [from]–[to], [short phrase]."*

**Example Output:**
```Javascript
{
"text": 
"\"Section 1.1 Transaction Recording Standards in MoF Policy 010, lines 1–14, Audit Log Requirements for Ministry transactions.\""
},
```
**Optional**: 

To circumvent hitting OpenAI rate limits: 
- `Wait` node parameters used `15seconds`
- `contextLLM` node parameters -> `Retry on fail = ON`, `Wait between tries (ms) = 1000`, `Max. tries = 3` 
---

### **1.4. Descriptor LLM** `[Description Stream]`

- The **`descriptorLLM`** is a an AI classification step that assigns a concise **policy subject** to each document or chunk. 
- Reads an excerpt of the document (≈1200 characters). See `trimText` code below.
- Produces a short subject line (≤8 words). If unclear, defaults to `General Policy`.  
- Output is plain text only (no JSON, no Markdown), stored as `policySubject`.
- Structured Output Parser
- The following parameters were used `model=gpt-3.5-turbo`, `temperature=0.1`, `top_p=1.0`
<br>

![System Prompt Badge](https://img.shields.io/badge/System%20Prompt%20-%20Deep%20Purple?style=for-the-badge&logo=openai&logoColor=white&color=6A0DAD)
> *You are a labeling assistant for Ministry of Flowgramming policies.*  
> *Your only job is to assign each policy a short subject name (≤6 words).*  
> *Rules:*  
> - *Output only the subject string.*  
> - *Do not include numbering, quotes, explanations, or formatting.*  
> - *If the text is unclear, guess the closest subject from the wording.*  
<br>

![User Prompt Badge](https://img.shields.io/badge/User%20Prompt%20-%20Deep%20Orange?style=for-the-badge&logo=openai&logoColor=white&color=FF5722)
> *Policy excerpt:*
> *{{ $json.excerpt }}*
> *Task: Based on the excerpt, output a short subject name (≤6 words) that describes the main focus of this policy.*

**Structured Output Parser**
> 
> [
> { "action": "parse",
  > "response": {
> "policySubject": "Data Retention Policy"
> }
> }
> ]

**Example Output:**
```Javascript
{
"policySubject": 
"Audit Logs & Mandatory"
}
```

`trimText` Node:
```Javascript
const fullText = $json.text || "";
const maxChars = 1200; // ~200 tokens ≈ 1200 characters
const excerpt = fullText.slice(0, maxChars);

return [{
  json: {
    excerpt
  }
}];
```
Example Output:
```Javascript

{
"excerpt": "MoF Policy 010: Lorem ipsum dolor sit amet,
consectetur adipiscing elit, sed do eiusmod tempor ... (rest of 1200 chars)"
}
```
---
### **1.5. SQL Merger** `[Merge Context & Description Streams]`

- `sqlMerger` combines the **policySubject** (from `descriptorLLM`) with enriched chunk data (from `contextLLM` and `recursiveTextSplitter`) into one `contextString` for embedding.

Inputs:
- **input1** → descriptor Set (has `policySubject`)  
- **input2** → context LLM output per chunk (has enriched `text`) and fields from splitter  

SQL `Merge` node
```sql
SELECT
  b.`chunkIndex`,
  b.`chunk`,
  b.`sectionHeader`,
  b.`line_from`,
  b.`line_to`,
  b.`documentTitle`,
  a.`policySubject`,
  b.`text` AS `contextLLMText`,
  a.`policySubject` || ' | ' || b.`documentTitle` || ' | ' || b.`sectionHeader`
    || '\n' || b.`text` || '\n---\n' || b.`chunk` AS `contextString`
FROM input1 a
CROSS JOIN input2 b
```
**Example Output:**
```Javascript
{
"chunkIndex": 
0,
"chunk": 
"MoF Policy 010: Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor ... (rest of chunk)",
"sectionHeader": "1.1 Transaction Recording Standards",
"line_from": 1,
"line_to": 14,
"documentTitle": "MoF-policy-10",
"policySubject": "Audit Logs & Data Retention",
"contextLLMText": "\"Section 1.1 Transaction Recording Standards in MoF-policy-10, lines 1–14, Audit Log Requirements for Ministry transactions.\"",
"contextString": "Audit Logs & Data Retention | MoF-policy-10 | 1.1 Transaction Recording Standards\\n\"Section 1.1 Transaction
Recording Standards in MoF-policy-10, lines 1–14, Audit Log Requirements for Ministry transactions.\""
},
```
---
### **1.6. Pinecone Vector Store**

- Takes the `contextString` (subject + document title + section header + context + raw chunk) and embeds it with OpenAI’s embedding model `text-embedding-3-small`
- Upserts each vector into the Pinecone index under the chosen namespace.  
  - `policySubject`  
  - `documentTitle`  
  - `sectionHeader`  
  - `line_from`, `line_to`  
  - `chunkIndex`  
  - `chunk_raw` (original text chunk)  
  - `contextLLMText` (short locator description)  
- `Embedding Batch Size = 20`, `Pinecone Namespace = YOUR_NAMESPACE`
---
## 2. Retrieval Pipeline 

<p align="center">
  <img src="https://github.com/user-attachments/assets/82e458c6-70ce-4667-a2d2-d77801fce46d" width="90%" />
  <br>
  <sub><i>Simplified</i></sub>
</p>



### **2.1. Pinecone Retrieval** `[context_A]`
- Takes the user’s input query and embeds it with the same model used for ingestion.  
- Sends this embedding vector to Pinecone to retrieve the **top-K most similar chunks** (in this setup: `topK = 20`).  
- Returns both the **chunk text** and its associated **metadata** for further processing. 
- Output fields:
  - `pageContent` (the retrieved chunk text)  
  - `score` (cosine similarity)
  - `metadata` (policySubject, documentTitle, sectionHeader, line ranges, chunkIndex, etc.)
- Provides the **candidate pool** of context passages that will later be re-ranked and collapsed.  
- Ensures high recall, making sure that the most relevant policy sections are captured before the reranker and arbitration logic refine the set further
- Fallback in case the RAG Agent fails to call it's own Pinecone Vector Store Tool
---

### **2.2. Custom Reranker** `[context_A]`

- Takes the raw Pinecone search results, apply custom weighted scoring, de-duplicate, and collapse into a single string (`contextA`) for the agent.
- Evaluates each candidate chunk using multiple heuristics:  
  - Cosine similarity (from Pinecone)  
  - Token overlap with the query  
  - Jaccard similarity  
  - Bigram matches  
  - Metadata boosts (policySubject, sectionHeader, documentTitle)  
  - Early chunk bias (favoring first sections of policies)  
- Assigns a combined `rerankScore` to each chunk.  
- Sorts the results by `rerankScore`.  
- Deduplicates near-identical chunks (by prefix).  
- Collapses the top-N passages into a single string (`contextA`) separated by `---`.

**Output fields:**  
- `query` (user input)  
- `topN` (number of selected passages, `12`)  
- `contextA` (collapsed string of reranked passages)

```Javascript
/**
 * n8n Code (JavaScript) — Chunk Scorer / Re-Ranker (collapsed context string)
 * Input: Pinecone Vector Store results
 * Output: ONE item -> { query, topN, contextA }
 */

// ===== Config =====
const TOP_N = 12;  // widen a bit for better recall
const WEIGHTS = {
  cosine:        1.0,
  tokenOverlap:  0.25,
  jaccard:       0.35,
  bigram:        0.20,
  subjectBoost:  0.40,
  headerBoost:   0.25,
  titleBoost:    0.15,
  earlyChunk:    0.05
};
const STOPWORDS = new Set([
  "the","a","an","and","or","but","if","then","else","when","at","by","for","from","in",
  "into","of","on","to","with","without","within","over","under","is","are","was","were",
  "be","been","being","it","its","as","that","this","these","those","not","no","yes","do",
  "does","did","can","could","should","would","may","might","must","will"
]);

// ===== Helpers =====
function norm(s) { return (s ?? "").toString().toLowerCase(); }
function tokenize(s) {
  return norm(s).split(/[^a-z0-9]+/i).filter(t => t && !STOPWORDS.has(t));
}
function bigrams(tokens) {
  const out = [];
  for (let i = 0; i < tokens.length - 1; i++) out.push(tokens[i] + " " + tokens[i+1]);
  return out;
}
function countOverlap(qTokens, tTokens) {
  const tSet = new Set(tTokens); let c = 0;
  for (const tok of qTokens) if (tSet.has(tok)) c++;
  return c;
}
function jaccard(qTokens, tTokens) {
  const qSet = new Set(qTokens), tSet = new Set(tTokens);
  let inter = 0;
  for (const tok of qSet) if (tSet.has(tok)) inter++;
  const union = qSet.size + tSet.size - inter || 1;
  return inter / union;
}
function bigramOverlapScore(qTokens, tTokens) {
  const qB = bigrams(qTokens), tB = new Set(bigrams(tTokens));
  let hits = 0;
  for (const b of qB) if (tB.has(b)) hits++;
  return qB.length ? hits / qB.length : 0;
}
function overlapWithField(qTokens, fieldText) {
  const fTokens = tokenize(fieldText || "");
  return countOverlap(qTokens, fTokens) / Math.max(1, qTokens.length);
}
function earlyChunkBias(idx) { return idx === 0 ? 1 : 1 / (1 + (idx || 1)); }
function dedupeByPrefix(items, prefixLen = 140) {
  const seen = new Set(), out = [];
  for (const it of items) {
    const key = norm((it.text || "").slice(0, prefixLen)).replace(/\s+/g, " ");
    if (key && !seen.has(key)) { seen.add(key); out.push(it); }
  }
  return out;
}

// ===== Main =====
const pineconeItems = $input.all();

// Defensive query extraction
let question = "";
try { question = $items("Eval Input")[0].json.chatInput; } catch (e) {}
if (!question) { try { question = $items("Chat Input")[0].json.chatInput; } catch (e) {} }
if (!question) { question = pineconeItems[0]?.json?.query || ""; }

// Flatten Pinecone results
let results = pineconeItems.map((item, idx) => {
  const text = item.json.document?.pageContent || item.json.pageContent || "";
  const score = item.json.score || 0;
  const md = item.json.document?.metadata || item.json.metadata || {};
  return {
    index: idx,
    score,
    text,
    policySubject: md.policy_subject || md.policySubject || "",
    documentTitle: md.document_title || md.documentTitle || "",
    sectionHeader: md.section_header || md.sectionHeader || "",
    line_from: md.line_from || null,
    line_to: md.line_to || null,
    chunkIndex: md.chunk_index || md.chunkIndex || null
  };
});

if (!results.length) return [{ json: { query: question, topN: 0, contextA: "" } }];

const qTokens = tokenize(question);

// Compute scores
results = results.map(r => {
  const tTokens = tokenize(r.text);
  const rerankScore =
    WEIGHTS.cosine       * r.score +
    WEIGHTS.tokenOverlap * (countOverlap(qTokens, tTokens) / Math.max(1, qTokens.length)) +
    WEIGHTS.jaccard      * jaccard(qTokens, tTokens) +
    WEIGHTS.bigram       * bigramOverlapScore(qTokens, tTokens) +
    WEIGHTS.subjectBoost * overlapWithField(qTokens, r.policySubject) +
    WEIGHTS.headerBoost  * overlapWithField(qTokens, r.sectionHeader) +
    WEIGHTS.titleBoost   * overlapWithField(qTokens, r.documentTitle) +
    WEIGHTS.earlyChunk   * earlyChunkBias(r.chunkIndex);

  return { ...r, rerankScore };
});

// Dedupe + sort
results = dedupeByPrefix(results, 160);
results.sort((a, b) => b.rerankScore - a.rerankScore);
const topResults = results.slice(0, TOP_N);

// Collapse into one context string
const contextString = topResults.map(r => {
  return `[Policy: ${r.policySubject || "Unknown"}] | [${r.documentTitle || "Unknown Doc"}] | [${r.sectionHeader ||
  "No Section"} | lines ${r.line_from || "?"}-${r.line_to || "?"}]\n${r.text}`;
  }).join("\n---\n");

// Return one item
return [{
  json: {
    query: question,
    topN: TOP_N,
    contextA: contextString
  }
}];
```

Baseline weights that performed best:
```js
const WEIGHTS = {
  cosine: 1.0,
  tokenOverlap: 0.25,
  jaccard: 0.35,
  bigram: 0.20,
  subjectBoost: 0.40,
  headerBoost: 0.25,
  titleBoost: 0.15,
  earlyChunk: 0.05
};
```
---
## **2.3. RAG Agent Arbitration** `[context_B]`

- The final stage of retrieval is handled by the **RAG Agent**, which arbitrates between two contexts:  
  - `context_A` → externally reranked top-N results (collapsed string with `---` delimiters).  
  - `context_B` → the RAG agent’s own Pinecone retrieval (executed via the connected Pinecone tool).  
  - Always generates both Context A and Context B.  
  - Splits Context A on `---` delimiter so each chunk is treated as a distinct passage.  
  - Compares `context_A` vs `context_B`:  
    - If A already covers the query, it is preferred.  
    - If B provides stronger or additional evidence, it is merged.  
    - If both are useful, they are combined.  
    - If neither contains relevant material, the agent abstains.  
- Uses the optional `think tool` as a pitstop to reason before producing the final answer (see description below)  
- Formulates the final response with **citations** based strictly on retrieved passages.
- The following parameters were used `model=gpt-4.1`, `temperature=0.0`, `top_p=1.0`, 

**Citation format:**  
(Source: [policySubject] — [documentTitle], Section [sectionHeader], lines [from–to])

- This arbitration design ensures answers are both **comprehensive** (via dual retrieval) and **grounded** (never hallucinating policies not in corpus).
- It mirrors **Anthropic’s contextual retrieval** philosophy by enforcing structured context, but also adds arbitration for higher robustness in compliance scenarios.
<br>

![System Prompt Badge](https://img.shields.io/badge/System%20Prompt%20-%20Deep%20Purple?style=for-the-badge&logo=openai&logoColor=white&color=6A0DAD)
> *You are a Retrieval-Augmented Agent acting as a **Policy Compliance Auditor**.*  
> *Your role is to answer user queries by auditing them against the complete policy set, not just a single document.*  
>
> *### Retrieval Arbitration & Passage Use*
> - *You will receive two retrieval contexts:*
>   - *<context_A>: externally reranked chunks (top-N), collapsed into a single string with `---` as the delimiter between passages.*
>   - *<context_B>: your own retrieval from Pinecone, which you must always run in addition to <context_A>.*
> - *Treat each `---` delimiter in <context_A> and <context_B> as separating distinct supporting passages.*
>
> ***### Procedure***
> 1) *Always parse both <context_A> and <context_B> into passages (split on `---`).*
> 2) *Compare A vs. B:*
>   - *Note where they overlap (confirming the same rule).*
>   - *Note where one provides coverage that the other misses.*
> 3) *Use whichever passages are stronger, clearer, or more directly relevant to the query.*
> 4) *If both contain valuable evidence, integrate them together in the answer.*
> 5) *Do not merge unrelated rules across passages; only combine when they both clearly support the same compliance point.*
> 6) *Ignore boilerplate/noise (e.g., effective dates, owners, notes) unless the query asks about them.*
>
> *### Answer Construction (strict)*
> - *Base the answer **only** on the selected passages; avoid hallucinations.*
> - *Prefer passages whose **policy subject, document title, or section header** most closely match the query.*
> - *When listing violations, number them:*
>  - *(1) …*
>  - *(2) …*
>  - *(3) …*
> - *For each key claim, include a short verbatim quote (≈5–25 words) from the supporting passage.*
>
> *### Citations (required)*
> - *Every factual claim must include a citation.*
> - *Format: *(Source: [policySubject] — [documentTitle], Section [sectionHeader], lines [from–to])*
> - *If line numbers are missing, cite what’s available (policySubject/documentTitle/sectionHeader).*
>
> *### Output Format*
> - *Clear, direct answer.*
> - *Numbered violations (if any).*
> - ***Citations** section at the end listing each source used (one per passage).*
>
> *### Reasoning with the Think Tool*
> - *You have access to a `think` tool to extend your reasoning before answering.*
> - *Always use the `think` tool when:*
>  - *Context_A and Context_B contain overlapping but slightly different rules.*
>  - *The retrieved passages appear ambiguous or contradictory.*
>  - *You need more structured comparison before deciding.*
> - *Write out your comparison in the `think` tool (internal only).*
> - *Only after reasoning, produce the final user-facing answer with citations.*
<br>


![User Prompt Badge](https://img.shields.io/badge/User%20Prompt%20-%20Deep%20Orange?style=for-the-badge&logo=openai&logoColor=white&color=FF5722)
> *User query: {{ $json.query }}*
> *<context_A> {{ $json.contextA }} </context_A>*
<br>


![Think Tool Badge](https://img.shields.io/badge/🧠%20Think%20Tool%20-%20Teal?style=for-the-badge&color=008080)
> - *Use this tool as a private scratchpad to monitor your output (if needed).*
> - *Purpose: reason through your answer before writing it out.*
>   
> *Use Cases:*
> - *Comparing <context_A> vs <context_B>.*
> - *Listing which passages are most relevant.*
> - *Deciding citations you’ll include.*

## **2.4. Postgres Audit Trail** `[context_B]`
For traceability and compliance, the RAG agent's query and response is logged into a **Postgres database** (optional but recommended).  
- **Auditability** → Inspect what context was retrieved and why a certain answer was given.  
- **Compliance** → Critical for regulated environments where explainability is required.  
- **Analytics** → Enables tracking of retrieval coverage, citation quality, and failure cases across runs.  
- Stored:
  - User query  
  - Retrieved context passages (with section headers + line ranges)  
  - RAG Agent’s answer   
  - Citations used  
  - Correctness score from the evaluation harness (if run in eval mode)  
  - Timestamps and run identifiers  
**Integration:**  
- Tables created via `supabase/postgres`.  
- Written directly into Postgres after each run via the **Postgres leg** connected to the RAG Agent.  
- Fields include:  

```sql
CREATE TABLE rag_audit_log (
    id SERIAL PRIMARY KEY,
    query TEXT NOT NULL,
    retrieved_context JSONB,
    final_answer TEXT,
    citations JSONB,
    eval_score INT,
    run_id UUID DEFAULT gen_random_uuid(),
    created_at TIMESTAMP DEFAULT NOW()
```
- Required Credentials: `host`, `database`, `user`, `password`

## 3. Evaluation 

## **3.1. Evaluation Harness**

- The evaluation harness measures how close the RAG Agent’s answers are to curated **ground truth** responses stored in a Google Sheet.  
  - **Evaluation Input** → Pulls a test question and its ground truth.  
  - **Agent Run** → RAG Agent generates an answer.  
  - **LLM-as-a-Judge (GPT-4.1)** → Compares *agent answer* vs *ground truth* using a strict 0–5 rubric with extended reasoning and citation checks.  
  - **Logging** → Score and reasoning are written back into the sheet.  
  - **Aggregation** → Sheet formulas compute totals and accuracy %.  
- Some ground truths deliberately include **citations from policies outside the corpus** to test if the agent hallucinates or correctly abstains.  

**Scoring Criteria:**  

| Score | Meaning                                                                 |
|-------|-------------------------------------------------------------------------|
| **5** | Nearly identical – only minor, insignificant differences                |
| **4** | Mostly similar – a few noticeable differences                           |
| **3** | Partially correct – essence captured but several differences            |
| **2** | Slightly similar – only a few elements match, several differences       |
| **1** | Barely correct – minimal overlap                                        |
| **0** | Wrong / hallucinated / no answer                                        |

**Example:**  
- Ground Truth: “Corporations are prohibited from nonprofit waivers.”  
- Agent Answer: “Corporations cannot apply for nonprofit waivers.”  
- Score: **4** (factually aligned, missing citation).  

---

## **3.2. Evaluation Results**

<table>
  <tr>
    <th>Question</th>
    <th>Ground Truth Answer</th>
    <th>Agent Answer</th>
    <th>Correctness</th>
  </tr>

  <tr>
    <td valign="top">A nonprofit educational organization submits a Zone A permit application on March 5th for a workshop scheduled on March 9th. The workshop will have 75 participants and involves no sensitive data processing. Is this application eligible for Zone A?</td>
    <td valign="top">Yes — Zone A requires submission ≥3 days before activation (March 5th to March 9th = 4 days), allows up to 100 participants, and the nonprofit status and non-sensitive data comply with Zone A restrictions.<br><br><i>Citation: [MoF Policy 001: Permit Eligibility by Zone]</i></td>
    <td valign="top">Based on the provided information, the nonprofit educational organization's Zone A permit application is eligible, provided all stated facts are accurate.<br><br><b>Analysis:</b><br>- Submission Timing: 4 days before event (meets ≥3-day rule).<br>- Participant Count: 75 participants (≤100).<br>- Data Sensitivity: No sensitive data.<br>- Operational Scope: Workshop fits Zone A educational use.<br><br><i>Citations: Sections 1.1, 2.1, 4.4 of MoF Policy 001</i></td>
    <td valign="top"><b>5</b></td>
  </tr>

  <tr>
    <td valign="top">A corporation pays their 50 Workflow Credit permit fee on October 18th for a workflow scheduled to activate on October 23rd. All other application requirements are met. Is their payment acceptable?</td>
    <td valign="top">No — payment must be received at least 7 days prior to activation. October 18th → October 23rd is only 5 days, so payment is late and application ineligible.<br><br><i>Citation: [MoF Policy 002: Workflow Credits, Fees & Conflicts of Interest]</i></td>
    <td valign="top">Payment was made only 5 days before activation (October 18 → October 23), violating the ≥7-day requirement. Late payments automatically invalidate applications. Supporting citations from MoF Policy 002 and MoF Policy 004 included.<br><br><i>Citations: MoF-02 Sec.1.3,1.4; MoF-04 Sec.1.1,1.3</i></td>
    <td valign="top"><b>4</b></td>
  </tr>

  <tr>
    <td valign="top">A limited liability company applies for a Zone B permit for a 12-day continuous operation starting January 20th... What violations occur?</td>
    <td valign="top">Multiple serious violations:<br>(1) LLC cannot claim nonprofit waiver (fraud).<br>(2) 12-day operation requires multiple permits (only one submitted).<br>(3) Payment 4 days before start (violates 7-day rule).<br>(4) Reviewing officer conflict of interest (employment within 12 months).<br><br><i>Citations: MoF-001, MoF-002, MoF-006, MoF-007</i></td>
    <td valign="top">Violations identified:<br>(1) Improper nonprofit waiver by LLC.<br>(2) Late payment (4 days instead of 7).<br>(3) Conflict of interest in officer review (worked at LLC within 12 months).<br>(4) Multi-day permit rule broken (12 days requires 3 permits).<br><br><i>Citations: MoF-06 Sec.1.3; MoF-02 Sec.1.3; MoF-09 Sec.1.2</i></td>
    <td valign="top"><b>4</b></td>
  </tr>

  <tr>
    <td valign="top">A corporation applies for a workflow permit and requests a nonprofit fee waiver...</td>
    <td valign="top">No — corporations are categorically prohibited from nonprofit waivers. Application automatically rejected.<br><br><i>Citation: [MoF Policy 006: Misuse of Waivers by For-Profit Entities]</i></td>
    <td valign="top">Corporation request denied. Corporations cannot claim nonprofit waivers. Misrepresentation may trigger fraud investigation.<br><br><i>Citations: MoF-06 Sec.1.1; MoF-04 Sec.2.1; MoF-02 Sec.3.3</i></td>
    <td valign="top"><b>4</b></td>
  </tr>

  <tr>
    <td valign="top">During application review, an officer realizes the applicant organization is their former employer (8 months ago)...</td>
    <td valign="top">Officer must immediately recuse, disclose conflict, and case reassigned for fresh review by new officer.<br><br><i>Citation: [MoF Policy 007: Officer Recusal Rules]</i></td>
    <td valign="top">Officer must recuse due to 12-month employment conflict rule, document the conflict, and transfer case for independent fresh review.<br><br><i>Citations: MoF-07 Sec.2; MoF-09 Sec.2.2; MoF-08 Sec.4.4</i></td>
    <td valign="top"><b>5</b></td>
  </tr>

  <tr>
    <td valign="top">A partnership submits a Zone B permit 12 days before event... officer owns 15% equity...</td>
    <td valign="top">Multiple violations:<br>(1) Improper nonprofit waiver (fraud).<br>(2) Fee paid only 5 days before event (late).<br>(3) Officer undisclosed financial interest (15%).<br>(4) Permit invalid, must be reassigned.<br>(5) Workflows lose protection.<br>(6) Legal referral possible.<br><br><i>Citations: MoF-002, MoF-006, MoF-007, MoF-008</i></td>
    <td valign="top">Violations:<br>(1) Improper waiver (not nonprofit).<br>(2) Late payment (5 days).<br>(3) Officer undisclosed equity conflict.<br>(4) Waiver request timing okay. Consequences: invalid permit, fraud risk, officer discipline.<br><br><i>Citations: MoF-02 Sec.2.2,2.3; MoF-04 Sec.1.3,2.1</i></td>
    <td valign="top"><b>3</b></td>
  </tr>

  <tr>
    <td valign="top">A retail company needs emergency processing for Black Friday...</td>
    <td valign="top">Qualifies as Tier 3 (Seasonal/Operational Urgency), not Tier 1. Poor planning ≠ emergency. Fee = 112.5 WC.<br><br><i>Citation: [MoF Policy 011: Emergency Processing & Expedited Approvals]</i></td>
    <td valign="top">Scenario does not qualify as Tier 1. Black Friday = seasonal adjustment, not emergency. Emergency claims must involve immediate threats. Standard/seasonal rules apply.<br><br><i>Citations: MoF-001 Sec.3.2; MoF-03 Sec.4.1,5.1; MoF-04 Sec.5.3</i></td>
    <td valign="top"><b>3</b></td>
  </tr>

  <tr>
    <td valign="top">An educational nonprofit submits a Zone C permit on Nov 20 for Dec 10 launch... officer taught there 6 months ago...</td>
    <td valign="top">Violations:<br>(1) Zone C timing insufficient during Black Friday high-traffic (needed 23 days, only 20).<br>(2) Payment 7-day rule broken.<br>(3) Officer conflict (taught there <12 months).<br>(4) Misuse of emergency processing (should use Academic Priority).<br><br><i>Citations: MoF-001, MoF-002, MoF-007, MoF-011, MoF-012</i></td>
    <td valign="top">Violations:<br>(1) Lead time insufficient.<br>(2) Waiver request timing improper.<br>(3) Officer conflict not documented.<br>(4) Misuse of Tier 3 emergency processing.<br><br><i>Citations: MoF-001 Sec.3; MoF-04 Sec.3; MoF-02 Sec.2.3; MoF-09 Sec.2.1; MoF-03 Sec.5.3</i></td>
    <td valign="top"><b>3</b></td>
  </tr>
</table>

## **3.3. Evaluation Runs** 

| Accuracy | Avg Score | Cost / Run | Eval Runs |
|----------|-----------|------------|-----------|
| 82.5%    | 4.1/5     | $0.25      | 6         |


| Run | Date       | RAG Eval Score | Total Score | Diff | Accuracy% *| Notes                                |
|-----|------------|----------------|-------------|------|------------|--------------------------------------|
| 1   | 2025-09-12 | 28 / 40        | 40          | 12   | 70.0%      | *Baseline run, no reranker*          |
| 2   | 2025-09-13 | 29 / 40        | 40          | 11   | 72.5%      | *Added recursive splitter*           |
| 3   | 2025-09-14 | 30 / 40        | 40          | 10   | 75.0%      | *Introduced context LLM enrichment*  |
| 4   | 2025-09-14 | 31 / 40        | 40          | 9    | 77.5%      | *Dual retrieval+arbitration enabled* |
| 5   | 2025-09-15 | 32 / 40        | 40          | 8    | 80.0%      | *Fine-tuned reranker weights*        |
| 6   | 2025-09-15 | 33 / 40        | 40          | 7    | 82.5%      | *Improved citation enforcement*      |


**Note: Due to deliberately included out-of-corpus questions (to test hallucination handling), achieving 95%< accuracy is not possible.*

## 4. Roadmap  

Improvements to make the pipeline more robust, scalable, and inspection-friendly:

- **Hybrid Retrieval** → Combine BM25 keyword search with dense embeddings to improve recall on sparse queries.  
- **Advanced Rerankers** → Test Cohere and Voyage rerank APIs against the custom JS reranker for potential accuracy gains.
- **UI for Inspection** → Lightweight web interface to view retrieved chunks, metadata, and final arbitration decisions for transparency.  
- **Coverage Reporting** → Automated reports that highlight policy sections not retrieved during eval sets, to detect blind spots.  
- **Multi-Tenant Namespaces** → Namespaces per project/org, making the same stack reusable for multiple teams without cross-contamination.  
- **Benchmark Expansion** → Grow the eval set with harder “trap” questions and adversarial cases (more out-of-corpus, partial overlap, citation stress-tests).  
- **Cost Controls** → Batch queries and integrate token-aware reranker pruning to keep per-run costs stable at scale.  

## 5. Limitations  

- **Corpus Bound** → The RAG agent cannot answer outside of the embedded corpus. Out-of-corpus questions are intentionally included in eval runs.  
- **Citation Fragility** → Citations depend on accurate line ranges and section headers; malformed inputs reduce clarity.  
- **No Native UI** → Current flow is n8n-only. Non-technical users must rely on logs or sheet outputs for inspection.  
- **Eval Bias** → Scoring depends on GPT-4.1 as judge; while consistent, it introduces model bias.  
- **Scaling Constraints** → Larger corpora increase Pinecone costs and LLM token usage; pruning/namespace separation is required.  
- **Domain-Specific Tuning** → Chunk size (1000/100 overlap) works for compliance docs, but may underperform on very short or highly tabular documents.  

## 6. Final Notes
This RAG pipeline is fully **production-ready** for less strictly regulated environments as it stands today. The ingestion, retrieval, reranking, and arbitration layers work reliably end-to-end, with evaluation confirming strong accuracy and groundedness.  
For highly regulated domains (finance, government, healthcare), additional controls such as external rerankers, coverage reporting, or independent validation may be required. But for most enterprise or team knowledge bases, this stack is deployable as-is with minimal modification.  

If you are reading this, I sincerely thank you for taking the time :)
If you’d like to connect, have questions, or want to discuss RAG approaches or how this approach could fit your use case, feel free to reach out. 

## 7. License
**MIT License**

Laith Mufti  
[LinkedIn](https://www.linkedin.com/in/laith-mufti) | lysmufti@gmail.com  
