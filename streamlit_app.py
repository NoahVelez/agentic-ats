"""Streamlit recruiter dashboard for the Agentic ATS."""

import hmac
import os

import httpx
import streamlit as st

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://localhost:8000",
).rstrip("/")

API_KEY = os.getenv("APP_API_KEY", "")

HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

DEMO_CANDIDATES = [
    {
        "rank": 1,
        "candidate_id": "demo_candidate_01",
        "score": 0.91,
        "flags": [],
        "evaluation": {
            "claims": [
                {
                    "requirement_id": "R1",
                    "verdict": "met",
                    "reasoning": "Illustrative example of directly supported team leadership.",
                    "quote": "Led an analytics team of eight.",
                    "chunk_id": "demo_candidate_01:experience:1",
                },
                {
                    "requirement_id": "R2",
                    "verdict": "met",
                    "reasoning": "Illustrative example of directly supported SQL experience.",
                    "quote": "Built SQL reports for monthly business reviews.",
                    "chunk_id": "demo_candidate_01:skills:1",
                },
            ],
        },
    },
    {
        "rank": 2,
        "candidate_id": "demo_candidate_02",
        "score": 0.76,
        "flags": ["Example: one requirement needs clearer evidence."],
        "evaluation": {
            "claims": [
                {
                    "requirement_id": "R1",
                    "verdict": "partially_met",
                    "reasoning": "Illustrative example of evidence that needs recruiter review.",
                    "quote": "Partnered with analysts on weekly reporting.",
                    "chunk_id": "demo_candidate_02:experience:1",
                },
                {
                    "requirement_id": "R2",
                    "verdict": "met",
                    "reasoning": "Illustrative example of directly supported SQL experience.",
                    "quote": "Used SQL to prepare operational reports.",
                    "chunk_id": "demo_candidate_02:skills:1",
                },
            ],
        },
    },
]


st.set_page_config(
    page_title="Agentic ATS",
    page_icon="🎯",
    layout="wide",
)


def api_request(method, endpoint, **kwargs):
    """Send a request to the FastAPI backend."""
    try:
        response = httpx.request(
            method,
            f"{API_BASE_URL}{endpoint}",
            headers=HEADERS,
            timeout=30.0,
            **kwargs,
        )

        response.raise_for_status()

        if response.status_code == 204:
            return None

        return response.json()

    except httpx.HTTPStatusError as exc:
        try:
            body = exc.response.json()
        except ValueError:
            body = None
        detail = (
            body.get("detail", exc.response.text) if isinstance(body, dict) else exc.response.text
        )
        st.error(f"API error ({exc.response.status_code}): {detail}")
    except httpx.RequestError as exc:
        st.error(f"Could not connect to the API: {exc}")

    return None


def show_candidate(candidate):
    """Display one candidate's evaluation."""
    with st.expander(
        f"#{candidate['rank']} — {candidate['candidate_id']} (Score: {candidate['score']:.2f})"
    ):
        st.write("**Flags**")

        if candidate.get("flags"):
            for flag in candidate["flags"]:
                st.warning(flag)
        else:
            st.write("No flags.")

        evaluation = candidate.get("evaluation", {})

        st.write("**Requirement evaluations**")

        for claim in evaluation.get("claims", []):
            verdict = claim.get("verdict", "unknown")

            st.markdown(f"**{claim.get('requirement_id', 'Requirement')}** — `{verdict}`")

            st.write(claim.get("reasoning", ""))

            if claim.get("quote"):
                st.caption(f'Evidence: "{claim["quote"]}"')

            if claim.get("chunk_id"):
                st.caption(f"Evidence reference: {claim['chunk_id']}")

            st.divider()

        decision = candidate.get("decision")

        if decision:
            st.write(f"**Decision:** {decision.get('action')}")
            if decision.get("note"):
                st.write(decision["note"])


def show_run(run):
    """Display the current screening run."""
    st.subheader("Screening progress")

    col1, col2, col3 = st.columns(3)

    col1.metric("Status", run.get("status", "Unknown"))
    col2.metric("Current stage", run.get("stage", "Unknown"))
    col3.metric(
        "Candidates",
        len(run.get("shortlist", [])),
    )

    st.caption(f"Run ID: {run.get('run_id')}")

    if run.get("error"):
        st.error(run["error"])

    status = run.get("status")

    if status == "awaiting_clarification":
        st.warning("Recruiter clarification is required.")

        questions = run.get("pending_questions", [])

        if questions:
            with st.form("clarification_form"):
                answers = {}

                for question in questions:
                    label = question["text"]

                    if question.get("about_requirement"):
                        label += f"\nRelated requirement: {question['about_requirement']}"

                    answers[question["id"]] = st.text_area(
                        label,
                        key=f"answer_{run['run_id']}_{question['id']}",
                    )

                submitted = st.form_submit_button("Submit answers and resume screening")

                if submitted:
                    if any(not value.strip() for value in answers.values()):
                        st.error("Please answer every question.")
                    else:
                        result = api_request(
                            "POST",
                            f"/api/runs/{run['run_id']}/clarifications",
                            json={"answers": answers},
                        )

                        if result:
                            # Replace the cached awaiting_clarification run so
                            # the form is not shown again after the rerun.
                            refreshed = api_request("GET", f"/api/runs/{run['run_id']}")
                            if refreshed:
                                st.session_state["current_run"] = refreshed
                            else:
                                st.session_state.pop("current_run", None)
                            st.rerun()

    elif status in {
        "queued",
        "requirements",
        "searching",
        "evaluating",
        "verifying",
    }:
        st.info("Screening is in progress. Select Refresh to check the latest status.")

    elif status in {"awaiting_review", "completed"}:
        st.success("Screening results are available.")

    if run.get("shortlist"):
        st.subheader("Ranked candidates")

        for candidate in run["shortlist"]:
            show_candidate(candidate)

    usage = run.get("usage", {})

    with st.expander("Run usage"):
        st.write(f"Input tokens: {usage.get('tokens_in', 0):,}")
        st.write(f"Output tokens: {usage.get('tokens_out', 0):,}")
        st.write(f"Estimated cost: ${usage.get('cost_usd', 0):.4f}")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

st.title("🎯 Agentic ATS")
st.caption("AI-assisted recruiter screening dashboard")

health = api_request("GET", "/api/health")

if health:
    st.sidebar.success("Backend connected")
    st.sidebar.write(f"Vector store loaded: {health.get('vector_store_loaded')}")
else:
    st.sidebar.error("Backend unavailable")

st.sidebar.caption(f"API: {API_BASE_URL}")

st.header("Job screening")

jobs = api_request("GET", "/api/jobs")

if jobs is None:
    st.error("Unable to load jobs. Check the backend and API key.")
    st.stop()

if not jobs:
    st.info("No jobs are currently available.")
    st.stop()

job_options = {f"{job['title']} ({job['job_id']})": job["job_id"] for job in jobs}

selected_job_label = st.selectbox(
    "Select a job",
    options=list(job_options.keys()),
)

selected_job_id = job_options[selected_job_label]

job = api_request("GET", f"/api/jobs/{selected_job_id}")

if job:
    with st.expander("View job description"):
        st.write(job["text"])

st.subheader("Precomputed demo shortlist")
st.info(
    "Illustrative synthetic example only. These rankings, scores, and evidence are not from a "
    "live screening run and do not represent real candidates."
)

for candidate in DEMO_CANDIDATES:
    show_candidate(candidate)

st.subheader("Optional live screening")

live_run_passcode = os.getenv("LIVE_RUN_PASSCODE", "")

if not live_run_passcode:
    st.warning("Live screening is disabled for this deployment.")
else:
    if "live_screening_unlocked" not in st.session_state:
        st.session_state["live_screening_unlocked"] = False

    if st.session_state["live_screening_unlocked"]:
        if st.button("Lock live screening"):
            st.session_state["live_screening_unlocked"] = False
            st.rerun()
    else:
        with st.form("live_screening_unlock_form"):
            entered_passcode = st.text_input("Live screening passcode", type="password")
            unlock_submitted = st.form_submit_button("Unlock live screening")

        if unlock_submitted:
            if hmac.compare_digest(entered_passcode, live_run_passcode):
                st.session_state["live_screening_unlocked"] = True
                st.rerun()
            else:
                st.error("Incorrect live screening passcode.")

    if st.session_state["live_screening_unlocked"] and st.button(
        "Start live candidate screening",
        type="primary",
    ):
        result = api_request(
            "POST",
            "/api/runs",
            json={
                "job_id": selected_job_id,
                "mode": "agentic",
            },
        )

        if result:
            st.session_state["active_run_id"] = result["run_id"]
            # Safe to set here: the Run ID widget has not been drawn yet this run.
            st.session_state["run_id_input"] = result["run_id"]
            st.success(f"Screening started: {result['run_id']}")
            st.rerun()

st.divider()

st.header("Screening run")

# A keyed widget keeps what the recruiter types. Passing value= from
# session state instead would recreate the widget whenever the active run
# changed and silently discard the newly typed run ID.
st.session_state.setdefault(
    "run_id_input",
    st.session_state.get("active_run_id", ""),
)

run_id = st.text_input(
    "Run ID",
    key="run_id_input",
    placeholder="Enter a screening run ID",
)

if st.button("Refresh run status"):
    if not run_id.strip():
        st.warning("Enter a run ID first.")
    else:
        run = api_request("GET", f"/api/runs/{run_id.strip()}")

        if run:
            st.session_state["active_run_id"] = run_id.strip()
            st.session_state["current_run"] = run

if st.session_state.get("current_run"):
    current_run = st.session_state["current_run"]

    if current_run.get("run_id") == run_id.strip():
        show_run(current_run)
    else:
        st.info("Select Refresh run status to load this run.")
elif st.session_state.get("active_run_id"):
    st.info("Select Refresh run status to retrieve your screening results.")
else:
    st.info("Start a screening run to see its progress and results.")
