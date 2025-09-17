# app.py
# Streamlit demo: group chat (5 users) + Create Structure using SBERT -> clustering -> templates
# Paste into ChatExtractorDemo/app.py and run: streamlit run app.py

import streamlit as st
st.write("DEBUG: App started")

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans, DBSCAN
import numpy as np
import re, json
import dateparser
from typing import List, Dict, Any

# -----------------------
# UI / app configuration
# -----------------------
st.set_page_config(page_title="Chat -> Structure Demo", layout="wide")
st.write("DEBUG: After set_page_config")
st.title("Group Chat → Auto Structure (Demo)")
st.write("DEBUG: After title")
st.write("5-user group chat demo. Type messages, then click **Create Structure** to extract actionable tasks.")

# -----------------------
# Model + helper functions (MUST be defined before summarize)
# -----------------------
MODEL_NAME = "all-MiniLM-L6-v2"

@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer(MODEL_NAME)

# regex + heuristics
MENTION_RE = re.compile(r"@(\w+)")
ASSIGN_RE = re.compile(r"\b(i can|i'll|i will|i can take|i can handle|i'll do|i will do|i can do|i'll take)\b", re.I)
ASSIGN_TO_RE = re.compile(r"\b(assign to|please assign to|assign(?:ed)? to)\s+@?(\w+)\b", re.I)
DEADLINE_KEYWORDS = ["by", "before", "on", "tomorrow", "today", "next", "this", "deadline", "due"]
PRIORITY_HIGH = ["urgent", "asap", "important", "priority", "immediately"]
PRIORITY_MEDIUM = ["soon", "next week", "this week"]
PRIORITY_LOW = ["whenever", "low priority", "later"]

def normalize_text(t: str) -> str:
    if not t:
        return ""
    t = t.strip()
    t = re.sub(r"http\S+", "", t)
    t = re.sub(r"\s+", " ", t)
    return t

def parse_due_date(text: str):
    dt = dateparser.parse(text, settings={'PREFER_DATES_FROM': 'future'})
    if dt:
        return dt.date().isoformat()
    return None

def detect_assignees(text: str, speaker: str, participants: List[str]):
    names = participants
    m = MENTION_RE.findall(text)
    if m:
        resolved = []
        for mention in m:
            for name in names:
                if name.lower().startswith(mention.lower()):
                    resolved.append(name)
                    break
            else:
                resolved.append(mention)
        return list(dict.fromkeys(resolved))
    if ASSIGN_RE.search(text):
        return [speaker]
    m2 = ASSIGN_TO_RE.findall(text)
    if m2:
        resolved = []
        for _, maybe in m2:
            for name in names:
                if name.lower().startswith(maybe.lower()):
                    resolved.append(name)
                    break
            else:
                resolved.append(maybe)
        return list(dict.fromkeys(resolved))
    return []

def detect_priority(text: str):
    t = text.lower()
    for w in PRIORITY_HIGH:
        if w in t:
            return "high"
    for w in PRIORITY_MEDIUM:
        if w in t:
            return "medium"
    for w in PRIORITY_LOW:
        if w in t:
            return "low"
    return "medium"

def shorten_title(text: str, max_words=7):
    text = text.strip()
    sentence_end = re.split(r'[.!?]\s', text)[0]
    words = sentence_end.split()
    if len(words) <= max_words:
        return sentence_end
    else:
        return " ".join(words[:max_words]) + "..."

def embed_messages(model, messages):
    texts = [normalize_text(m.get('text', '')) for m in messages]
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings

def cluster_embeddings(embeddings: np.ndarray, method="kmeans", n_messages=None):
    n = n_messages or embeddings.shape[0]
    if n == 0:
        return np.array([])
    if method == "kmeans":
        k = max(1, min(5, max(1, n // 3)))
        if k >= n:
            k = n
        model = KMeans(n_clusters=k, random_state=42)
        labels = model.fit_predict(embeddings)
        return labels
    else:
        model = DBSCAN(eps=0.35, min_samples=1, metric='cosine')
        labels = model.fit_predict(embeddings)
        return labels

def build_tasks(messages: List[Dict[str,Any]], participants: List[str], method="kmeans"):
    if not messages:
        return []
    model = load_model()
    embeddings = embed_messages(model, messages)
    labels = cluster_embeddings(embeddings, method=method, n_messages=len(messages))
    tasks = []
    labels_unique = sorted(set(labels.tolist()))
    for lab in labels_unique:
        idxs = [i for i, l in enumerate(labels) if l == lab]
        cluster_embs = embeddings[idxs]
        centroid = np.mean(cluster_embs, axis=0)
        dists = [np.linalg.norm(embeddings[i] - centroid) for i in idxs]
        rep_idx = idxs[int(np.argmin(dists))]
        rep_msg = messages[rep_idx]
        sorted_by_dist = [x for _, x in sorted(zip(dists, idxs))]
        top_idxs = sorted_by_dist[:2] if len(sorted_by_dist) >= 2 else sorted_by_dist
        description = " ".join([messages[i]['text'] for i in top_idxs])
        assignees = []
        for i in idxs:
            candidate = detect_assignees(messages[i]['text'], messages[i]['user'], participants)
            if candidate:
                for c in candidate:
                    if c not in assignees:
                        assignees.append(c)
        if not assignees:
            assignees = detect_assignees(rep_msg['text'], rep_msg['user'], participants)
        due_date = None
        for i in idxs:
            txt = messages[i]['text']
            if any(k in txt.lower() for k in DEADLINE_KEYWORDS):
                parsed = parse_due_date(txt)
                if parsed:
                    due_date = parsed
                    break
        combined_text = " ".join(messages[i]['text'] for i in idxs)
        priority = detect_priority(combined_text)
        task = {
            "title": shorten_title(rep_msg['text'], max_words=7),
            "description": description,
            "assignees": assignees if assignees else [],
            "due_date": due_date if due_date else "",
            "priority": priority,
            "source_messages": [messages[i]['id'] for i in idxs]
        }
        tasks.append(task)
    return tasks

# -----------------------
# Summarize Chat Section (uses helpers above)
# -----------------------

# --- Structure and Summary Generation ---
def generate_project_structure(messages, tasks=None):
    """
    Analyze chat and generate a project structure outline and a clear, readable summary/plan.
    """
    if not messages:
        return "No messages to analyze.", "No structure generated."
    texts = [normalize_text(m.get('text', '')) for m in messages if m.get('text') and isinstance(m['text'], str) and m['text'].strip()]
    if not texts:
        return "No messages to analyze.", "No structure generated."
    model = load_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    all_text = " ".join(texts).lower()
    # Topic detection
    if "app" in all_text or "application" in all_text:
        structure = """Project Structure for App Development:
1. Requirements Gathering: Define the app's purpose, target users, and core features.
2. UI/UX Design: Create wireframes and design the user experience for clarity and engagement.
3. Frontend Development: Build the user interface using modern frameworks and responsive design.
4. Backend Development: Develop server-side logic, APIs, and business rules.
5. Database Design: Structure data storage for scalability and security.
6. Integration & Testing: Connect all components and rigorously test for bugs and usability.
7. Deployment: Launch the app to production and ensure smooth rollout.
8. Documentation: Prepare user guides and technical documentation for maintainability.
9. Maintenance: Monitor, update, and support the app post-launch.
"""
        topic = "app"
    elif "website" in all_text:
        structure = """Project Structure for Website Development:
1. Requirements Gathering: Identify site goals, audience, and essential features.
2. Wireframing & Design: Sketch layouts and design visual elements for branding.
3. Frontend Development: Implement the design using HTML, CSS, and JavaScript.
4. Backend/API Development: Build server-side logic and APIs for dynamic content.
5. Content Creation: Write and organize engaging, relevant content.
6. SEO Optimization: Ensure the site is discoverable and ranks well in search engines.
7. Testing: Check for cross-browser compatibility and fix issues.
8. Deployment: Publish the site and verify accessibility.
9. Maintenance: Update content and monitor site health.
"""
        topic = "website"
    elif "data" in all_text or "analysis" in all_text:
        structure = """Project Structure for Data Analysis:
1. Problem Definition: Clarify the business question and success criteria.
2. Data Collection: Gather relevant datasets from reliable sources.
3. Data Cleaning: Remove errors, handle missing values, and standardize formats.
4. Exploratory Analysis: Visualize and summarize data to find patterns.
5. Modeling: Build predictive or descriptive models using statistical techniques.
6. Evaluation: Assess model performance and validate results.
7. Reporting: Communicate findings with clear visuals and actionable insights.
8. Deployment: Integrate models into production or deliver final reports.
"""
        topic = "data analysis"
    else:
        structure = "General Project Structure:\n1. Define Goals: Set clear objectives and desired outcomes.\n2. Plan Tasks: Break down work into actionable steps.\n3. Execute: Carry out tasks efficiently and collaboratively.\n4. Review & Iterate: Evaluate progress and refine the approach.\n5. Deliver Results: Complete the project and share outcomes.\n"
        topic = "general"

    # Improved summary/plan
    plan_lines = []
    if tasks is None:
        tasks = []
    if topic == "app":
        plan_lines.append("This group chat discusses building an application. The team is organizing the development process and assigning responsibilities.")
    elif topic == "website":
        plan_lines.append("This group chat is about creating a website. Members are planning the design, development, and deployment phases.")
    elif topic == "data analysis":
        plan_lines.append("This group chat is focused on a data analysis project. The team is preparing to collect, clean, and analyze data collaboratively.")
    else:
        plan_lines.append("This group chat is about a collaborative project. The team is discussing goals, tasks, and assignments.")

    if tasks:
        plan_lines.append(f"A total of {len(tasks)} main tasks have been identified:")
        for idx, t in enumerate(tasks, 1):
            line = f"{idx}. {t['title']}\n   - Description: {t['description']}"
            if t['assignees']:
                line += f"\n   - Assigned to: {', '.join(t['assignees'])}"
            if t['due_date']:
                line += f"\n   - Due by: {t['due_date']}"
            line += f"\n   - Priority: {t['priority'].capitalize()}"
            plan_lines.append(line)
    else:
        plan_lines.append("No specific tasks have been assigned yet. The team is still discussing requirements and responsibilities.")

    # Add a closing summary
    plan_lines.append("The plan involves clear task assignments, deadlines, and regular updates to ensure progress.")
    plan_lines.append("Team members are encouraged to communicate openly, share feedback, and clarify any uncertainties.")
    plan_lines.append("Periodic reviews and collaborative problem-solving will help keep the project on track and address any blockers.")

    # Ensure at least 10 lines
    while len(plan_lines) < 10:
        plan_lines.append("")
    summary = "\n".join(plan_lines[:10])
    return summary, structure

# -----------------------
# Helper: participants & session init
# -----------------------
DEFAULT_PARTICIPANTS = ["Aisha", "Bala", "Charu", "Deep", "Esha"]

if "participants" not in st.session_state:
    st.session_state.participants = DEFAULT_PARTICIPANTS.copy()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "msg_counter" not in st.session_state:
    st.session_state.msg_counter = 1

# -----------------------
# Simple input UI
# -----------------------
with st.sidebar:
    st.write("DEBUG: In sidebar")
    st.header("Send a message")
    sender = st.selectbox("Sender", options=st.session_state.participants, index=0)
    text = st.text_area("Message", height=80, placeholder="Type something like: 'I can handle the image upload by tomorrow.'")
    send = st.button("Send message")

if send:
    msg_id = f"m{st.session_state.msg_counter}"
    st.session_state.msg_counter += 1
    from datetime import datetime
    ts = datetime.now().isoformat()
    st.session_state.messages.append({"id": msg_id, "user": sender, "ts": ts, "text": text.strip()})
    st.rerun()

# show top Create Structure button
st.markdown("---")
st.write("DEBUG: After sidebar and top button")
col1, col2 = st.columns([1,4])
with col1:
    create_struct = st.button("🧠 Create Structure", key="create_structure_btn")
with col2:
    st.write("Click the button to generate tasks from the chat above. Everyone's messages are included.")

# display chat
st.subheader("Group Chat (latest at bottom)")
for m in st.session_state.messages:
    st.markdown(f"**{m['user']}**  ·  {m['ts']}  \n> {m['text']}")

# Summarize action (button)

# -----------------------
# Trigger: Create Structure (now shows an extractive summary + tasks)
# -----------------------

if create_struct:
    st.write("DEBUG: Entered create_struct block")
    st.info("Generating structure... SBERT model will load if not already downloaded (first run may take ~1–2 min).")
    with st.spinner("Embedding + clustering + extracting..."):
        # 1) build tasks
        tasks = build_tasks(st.session_state.messages, st.session_state.participants, method="kmeans")
        # 2) generate project structure and summary
    summary, structure = generate_project_structure(st.session_state.messages, tasks)

    st.success(f"Generated {len(tasks)} task(s).")

    # show the structure and summary
    st.subheader("Project Structure (auto-generated)")
    st.info(structure)
    st.subheader("Chat Summary (auto-generated)")
    st.info(summary)

    # show JSON + editable cards
    st.subheader("Generated Tasks (editable)")
    for i, t in enumerate(tasks, start=1):
        with st.expander(f"Task {i}: {t['title']}"):
            new_title = st.text_input(f"Title {i}", value=t['title'], key=f"title_{i}")
            new_desc = st.text_area(f"Description {i}", value=t['description'], key=f"desc_{i}", height=80)
            new_assignees = st.text_input(f"Assignees {i} (comma separated)", value=",".join(t['assignees']), key=f"assg_{i}")
            new_due = st.text_input(f"Due date {i}", value=t['due_date'], key=f"due_{i}")
            new_prio = st.selectbox(f"Priority {i}", options=["low","medium","high"], index={"low":0,"medium":1,"high":2}[t['priority']], key=f"prio_{i}")
            tasks[i-1]['title'] = new_title
            tasks[i-1]['description'] = new_desc
            tasks[i-1]['assignees'] = [x.strip() for x in new_assignees.split(",")] if new_assignees.strip() else []
            tasks[i-1]['due_date'] = new_due
            tasks[i-1]['priority'] = new_prio
            st.write("Source messages:")
            for sid in t['source_messages']:
                mm = next((m for m in st.session_state.messages if m['id']==sid), None)
                if mm:
                    st.markdown(f"- **{mm['user']}**: {mm['text']}  _(id: {mm['id']})_")
    st.subheader("Export / JSON")
    st.code(json.dumps(tasks, indent=2, ensure_ascii=False))
    if st.button("Copy JSON to clipboard"):
        st.write("Use your mouse to copy the JSON above, or right-click and Copy.")
