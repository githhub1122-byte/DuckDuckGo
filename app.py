import streamlit as st
from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

st.set_page_config(page_title="DDGS Search", page_icon="🔍", layout="wide")
st.title("Search App (ddgs)")


@st.cache_data(ttl=300, show_spinner=False)
def run_search(
    query: str,
    max_results: int = 10,
    region: str = "us-en",
    safesearch: str = "moderate",
    timelimit: str | None = None,
) -> list[dict[str, str]]:
    with DDGS(timeout=10) as ddgs:
        results = ddgs.text(
            query,
            region=region,
            safesearch=safesearch,
            timelimit=timelimit,
            max_results=max_results,
        )
        return list(results) if results else []


with st.sidebar:
    st.header("Search Settings")
    max_results = st.slider("Max results", min_value=1, max_value=25, value=10)
    region = st.selectbox("Region", options=["us-en", "uk-en", "de-de", "jp-jp", "wt-wt"], index=0)
    safesearch = st.selectbox("SafeSearch", options=["moderate", "on", "off"], index=0)
    timelimit_choice = st.selectbox(
        "Time limit",
        options=["Any time", "Past day (d)", "Past week (w)", "Past month (m)", "Past year (y)"],
        index=0,
    )
    timelimit_map = {
        "Any time": None,
        "Past day (d)": "d",
        "Past week (w)": "w",
        "Past month (m)": "m",
        "Past year (y)": "y",
    }
    timelimit = timelimit_map[timelimit_choice]

query = st.text_input("Enter a search query", placeholder="e.g., streamlit community cloud docs")

if st.button("Search", type="primary") or (query and st.session_state.get("auto_search")):
    cleaned = query.strip()
    if not cleaned:
        st.warning("Please enter a search query first.")
    else:
        try:
            with st.spinner("Searching..."):
                results = run_search(
                    cleaned,
                    max_results=max_results,
                    region=region,
                    safesearch=safesearch,
                    timelimit=timelimit,
                )
        except RatelimitException:
            st.error(
                "Search rate limit hit (HTTP 202 / throttling). Wait a moment, narrow your query, "
                "or try again later."
            )
            results = []
        except TimeoutException:
            st.error("The search request timed out. Try again or increase the timeout.")
            results = []
        except DDGSException as exc:
            st.error(f"Search provider error: {exc}")
            results = []

        if not results:
            st.info("No results returned.")
        else:
            st.caption(f"Showing {len(results)} result(s)")
            for item in results:
                title = item.get("title") or "Untitled"
                href = item.get("href") or ""
                body = item.get("body") or ""
                if href:
                    st.markdown(f"### [{title}]({href})")
                else:
                    st.markdown(f"### {title}")
                if body:
                    st.write(body)
                st.divider()
