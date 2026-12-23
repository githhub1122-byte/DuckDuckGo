import os
import streamlit as st
from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool
from duckduckgo_search import DDGS

st.set_page_config(page_title="DuckDuckGo Research Crew", page_icon="🔎", layout="wide")
st.title("DuckDuckGo Research Crew")


def get_secret_or_env(key: str, default: str = "") -> str:
    if key in st.secrets:
        return str(st.secrets[key])
    return os.environ.get(key, default)


@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo and return titles, URLs, and snippets."""
    results = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=6):
            title = item.get("title", "")
            href = item.get("href", "")
            body = item.get("body", "")
            results.append(f"- **{title}** ({href}): {body}")
    return "\n".join(results) if results else "No search results found."


with st.sidebar:
    st.header("Configuration")
    groq_api_key = st.text_input(
        "GROQ_API_KEY",
        value=get_secret_or_env("GROQ_API_KEY"),
        type="password",
    )
    model_name = st.text_input(
        "Groq Model ID",
        value=get_secret_or_env("GROQ_MODEL", "openai/gpt-oss-120b"),
        help="Use the Groq model ID without a 'groq/' prefix for OpenAI-compatible routing.",
    )
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.1)

topic = st.text_input("Research topic", placeholder="e.g., Latest developments in local AI agents")
run_btn = st.button("Run Research Crew", type="primary")


def build_llm(api_key: str, model: str, temp: float) -> LLM:
    clean_model = model.strip()
    if clean_model.startswith("groq/"):
        clean_model = clean_model.removeprefix("groq/")

    # CrewAI supports OpenAI-compatible endpoints via base_url + api_key.
    try:
        return LLM(
            model=clean_model,
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            temperature=temp,
            custom_openai=True,
        )
    except TypeError:
        return LLM(
            model=clean_model,
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            temperature=temp,
        )


def run_research_crew(research_topic: str, llm: LLM) -> str:
    researcher = Agent(
        role="Research Analyst",
        goal="Find accurate, up-to-date facts and sources using DuckDuckGo.",
        backstory="You verify claims against search results and separate facts from speculation.",
        tools=[duckduckgo_search],
        llm=llm,
        verbose=False,
    )

    writer = Agent(
        role="Technical Editor",
        goal="Turn research notes into a clear, structured Markdown brief.",
        backstory="You write concise briefings with explicit source links.",
        llm=llm,
        verbose=False,
    )

    research_task = Task(
        description=(
            f"Search DuckDuckGo for: {research_topic}. "
            "Collect key facts, dates, caveats, and source URLs."
        ),
        expected_output="Bullet-point research notes with URLs.",
        agent=researcher,
    )

    write_task = Task(
        description=(
            f"Using the research notes on '{research_topic}', write a concise Markdown report "
            "with Summary, Key Findings, Risks/Limitations, and Sources."
        ),
        expected_output="A clean Markdown report.",
        agent=writer,
    )

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],
        process=Process.sequential,
        verbose=False,
    )

    result = crew.kickoff()
    return getattr(result, "raw", str(result))


if run_btn:
    if not groq_api_key.strip():
        st.error("Please provide a `GROQ_API_KEY` in Streamlit Secrets, environment variables, or the sidebar.")
        st.stop()
    if not topic.strip():
        st.warning("Enter a research topic first.")
        st.stop()

    os.environ["GROQ_API_KEY"] = groq_api_key.strip()

    with st.spinner("Running research crew..."):
        try:
            llm = build_llm(groq_api_key.strip(), model_name, temperature)
            report = run_research_crew(topic.strip(), llm)
            st.markdown(report)
        except Exception as exc:
            st.error(f"Error running research crew: {exc}")
