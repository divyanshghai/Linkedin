"""Streamlit frontend for the infographic intelligence demo."""

from __future__ import annotations

import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Infographic Intelligence", page_icon="AI", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #f7f8fb; }
    section[data-testid="stSidebar"] { background: #0f172a; color: white; }
    .metric-card { padding: 1rem; border: 1px solid #e5e7eb; border-radius: 8px; background: white; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api(method: str, path: str, **kwargs):
    response = requests.request(method, f"{API_URL}{path}", timeout=120, **kwargs)
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(detail)
    return response


def ensure_session() -> str:
    if "session_id" not in st.session_state:
        st.session_state.session_id = api("POST", "/session/start").json()["session_id"]
    return st.session_state.session_id


session_id = ensure_session()

with st.sidebar:
    st.title("AI Infographic Lab")
    st.caption("Upload -> understand -> find gaps -> generate -> edit -> export")
    st.code(session_id, language="text")
    if st.button("Start New Session", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    st.divider()
    st.write("Backend")
    try:
        st.success(api("GET", "/health").json())
    except Exception as exc:
        st.error(f"API unavailable: {exc}")

st.title("Infographic Intelligence + Generation")
st.write("A demo-ready pipeline for uploaded LinkedIn-style infographic images.")

upload_col, status_col = st.columns([1.2, 0.8])
with upload_col:
    files = st.file_uploader(
        "Upload 10-20 reference infographics (PNG, JPG, WEBP)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )
    if st.button("1. Upload Batch", type="primary", disabled=not files):
        multipart = [("files", (file.name, file.getvalue(), file.type)) for file in files]
        with st.spinner("Validating images, filtering duplicates, and saving safe copies..."):
            try:
                st.session_state.ingest = api(
                    "POST", f"/ingest?session_id={session_id}", files=multipart
                ).json()
                st.success(f"Saved {len(st.session_state.ingest['saved_images'])} unique images.")
            except Exception as exc:
                st.error(exc)

with status_col:
    st.subheader("Run State")
    snapshot = None
    try:
        snapshot = api("GET", f"/session/{session_id}").json()
        st.metric("Feedback rounds", f"{snapshot.get('round_number', 0)}/10")
        st.metric("Opportunities", len(snapshot.get("opportunities", [])))
    except Exception as exc:
        st.warning(exc)

st.divider()

left, right = st.columns([0.95, 1.05])
with left:
    st.subheader("2. Extraction + Topic Intelligence")
    if st.button("Analyze Uploaded Infographics", use_container_width=True):
        with st.spinner("Running OCR, layout/style inference, embeddings, retrieval, and gap detection..."):
            try:
                st.session_state.analysis = api("POST", f"/analyze?session_id={session_id}").json()
                st.success("Analysis complete.")
            except Exception as exc:
                st.error(exc)

    analysis = st.session_state.get("analysis") or (snapshot if snapshot else {})
    if analysis.get("analysis"):
        st.json(analysis["analysis"], expanded=False)

with right:
    st.subheader("3. Topic Opportunities")
    opportunities = []
    if st.session_state.get("analysis"):
        opportunities = st.session_state.analysis.get("opportunities", [])
    elif snapshot:
        opportunities = snapshot.get("opportunities", [])

    selected = []
    for item in opportunities:
        checked = st.checkbox(
            f"{item['title']}  ({item['relevance_score']:.2f})",
            value=True,
            key=f"opp_{item['id']}",
        )
        st.caption(item["description"])
        if checked:
            selected.append(item["id"])

    user_direction = st.text_area("Generation direction", placeholder="Example: make it punchier for startup founders")
    if st.button("4. Generate Improved Infographic Content", use_container_width=True, disabled=not opportunities):
        payload = {"opportunity_ids": selected, "user_direction": user_direction}
        with st.spinner("Generating structured content in the detected style..."):
            try:
                st.session_state.generated = api(
                    "POST", f"/generate/{session_id}", json=payload
                ).json()
                st.success("Draft generated.")
            except Exception as exc:
                st.error(exc)

st.divider()

generated = st.session_state.get("generated")
if not generated and snapshot:
    generated = snapshot.get("generated")

edit_col, preview_col = st.columns([1, 1])
with edit_col:
    st.subheader("5. Human Feedback Iteration")
    if generated:
        st.text_input("Title", generated["title"], disabled=True)
        for section in generated["sections"]:
            with st.expander(section["heading"], expanded=False):
                st.write(section["body"])
                rewrite = st.text_area("Rewrite body", key=f"rw_{section['id']}")
                cols = st.columns(3)
                if cols[0].button("Rewrite", key=f"rewrite_{section['id']}"):
                    payload = {"action": "rewrite", "section_id": section["id"], "text": rewrite}
                    st.session_state.generated = api("POST", f"/feedback/{session_id}", json=payload).json()
                    st.rerun()
                if cols[1].button("Regenerate", key=f"regen_{section['id']}"):
                    payload = {"action": "regenerate", "section_id": section["id"], "text": ""}
                    st.session_state.generated = api("POST", f"/feedback/{session_id}", json=payload).json()
                    st.rerun()
                if cols[2].button("Remove", key=f"remove_{section['id']}"):
                    payload = {"action": "remove", "section_id": section["id"], "text": ""}
                    st.session_state.generated = api("POST", f"/feedback/{session_id}", json=payload).json()
                    st.rerun()
        added = st.text_area("Add a section")
        if st.button("Add Section", disabled=not added.strip()):
            st.session_state.generated = api(
                "POST", f"/feedback/{session_id}", json={"action": "add", "text": added}
            ).json()
            st.rerun()
    else:
        st.info("Generate content to enable editing.")

with preview_col:
    st.subheader("6. Render + Export")
    if generated:
        st.json(generated, expanded=False)
        if st.button("Render PNG", type="primary", use_container_width=True):
            with st.spinner("Rendering 1080x1350 output via Puppeteer/Pillow fallback..."):
                st.session_state.rendered = api("POST", f"/render/{session_id}").json()
        if st.session_state.get("rendered"):
            png_bytes = api("GET", f"/export/{session_id}/png").content
            st.image(png_bytes, caption="Final 1080x1350 PNG")
            st.download_button("Download PNG", png_bytes, file_name="infographic.png", mime="image/png")
        if st.button("Render Optional GIF", use_container_width=True):
            with st.spinner("Creating GIF carousel deliverable..."):
                st.session_state.gif = api("POST", f"/render/{session_id}/gif").json()
        if st.session_state.get("gif"):
            gif_bytes = api("GET", f"/export/{session_id}/gif").content
            st.download_button("Download GIF", gif_bytes, file_name="carousel.gif", mime="image/gif")
    else:
        st.info("The rendered preview appears here after generation.")

with st.expander("Raw session snapshot"):
    if snapshot:
        st.code(json.dumps(snapshot, indent=2), language="json")
