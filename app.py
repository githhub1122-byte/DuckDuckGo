import os
import streamlit as st
from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import BaseTool
from ddgs import DDGS
from pydantic import Field


class DuckDuckGoSearchTool(BaseTool):
    name: str = "DuckDuckGo Web Search"
    description: str = (
        "Search the web for recent facts, articles, statistics, and sources "
        "on a given query. Returns titles, URLs, and short snippets."
    )
    max_results: int = Field(default=6, description="Maximum search results to return.")

    def _run(self, query: str) -> str:
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=self.max_results))
        except Exception as exc:
            return f"Search error: {exc}"

        if not results:
            return "No search results found for that query."

        formatted = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "No title")
            href = item.get("href", "")
            body = item.get("body", "")
            formatted.append(f"{idx}. **{title}**\n   URL: {href}\n   Summary: {body}")

        return "\n\n".join(formatted)


def get_groq_api_key() -> str:
    # Reads from Streamlit Cloud Secrets first, then environment variables
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    return os.getenv("GROQ_API_KEY", "")


def build_and_run_crew(topic: str, api_key: str, model_name: str) -> str:
    os.environ["GROQ_API_KEY"] = api_key

    llm = LLM(
        model="groq/openai/gpt-oss-120b",
        api_key=api_key,
        temperature=0.3,
    )

    search_tool = DuckDuckGoSearchTool(max_results=6)

    researcher = Agent(
        role="Research Analyst",
        goal=f"Find accurate, up-to-date facts and credible sources about: {topic}",
        backstory=(
            "You are a thorough research analyst who uses web search to gather "
            "verified facts, key figures, viewpoints, and source links without inventing details."
        ),
        tools=[search_tool],
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    writer = Agent(
        role="Technical Report Writer",
        goal=f"Write a clear, well-structured Markdown research report on: {topic}",
        backstory=(
            "You turn raw research notes into clean, readable reports with an executive "
            "summary, key findings, practical takeaways, and a list of source URLs."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    research_task = Task(
        description=(
            f"Search DuckDuckGo for '{topic}'. Gather key facts, recent developments, "
            "important context, and source URLs. Only state claims supported by search results."
        ),
        expected_output=(
            "Bullet-point research notes grouped by subtopic, with exact source URLs."
        ),
        agent=researcher,
    )

    report_task = Task(
        description=(
            f"Using the research notes for '{topic}', write a structured Markdown report "
            "with: Title, Executive Summary, Key Findings, Risks/Limitations, and Sources."
        ),
        expected_output=(
            "A complete, well-formatted Markdown research report ready to display."
        ),
        agent=writer,
        context=[research_task],
    )

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, report_task],
        process=Process.sequential,
        verbose=False,
    )

    result = crew.kickoff()
    return getattr(result, "raw", str(result))


st.set_page_config(page_title="AI Research Agent", page_icon="🔎", layout="wide")
st.title("🔎 AI Research Agent (CrewAI + Groq + DuckDuckGo)")
st.caption("Enter a research topic to search the web with DuckDuckGo and generate a report.")

api_key = get_groq_api_key()
model_name = "groq/openai/gpt-oss-120b"

if not api_key:
    st.warning(
        "Missing **GROQ_API_KEY**. In Streamlit Community Cloud, open **Settings → Secrets** "
        'and add: `GROQ_API_KEY = "gsk_your_key_here"`.'
    )

topic = st.text_input(
    "Research Topic",
    placeholder="e.g., Renewable energy grid storage trends in 2026",
)

if st.button("Generate Report", type="primary", disabled=not api_key):
    if not topic.strip():
        st.error("Please enter a research topic first.")
    else:
        with st.spinner("Researching with DuckDuckGo and writing report..."):
            try:
                report_markdown = build_and_run_crew(
                    topic=topic.strip(),
                    api_key=api_key,
                    model_name=model_name,
                )
                st.markdown("---")
                st.markdown(report_markdown)
                st.download_button(
                    label="Download Report (.md)",
                    data=report_markdown,
                    file_name="research_report.md",
                    mime="text/markdown",
                )
            except Exception as exc:
                st.error(f"Error running research crew: {exc}")
