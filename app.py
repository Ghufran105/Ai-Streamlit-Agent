import os
import streamlit as st
from crewai import Agent, Task, Crew, LLM
from crewai.tools import BaseTool
from langchain_community.tools import DuckDuckGoSearchRun

# 1. Page Configuration
st.set_page_config(page_title="AI Research Agent", page_icon="🔎", layout="centered")
st.title("🔎 AI Research Agent")
st.caption("Powered by CrewAI, Groq (openai/gpt-oss-120b), and DuckDuckGo Search")

# 2. Load Groq API Key securely from Streamlit Secrets
if "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
else:
    st.warning("GROQ_API_KEY not found in Streamlit Secrets. You can enter it below for testing.")
    api_key_input = st.text_input("Enter your Groq API Key:", type="password")
    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input

# 3. Create a custom CrewAI Tool wrapping DuckDuckGo Search
class DuckDuckGoTool(BaseTool):
    name: str = "DuckDuckGo Web Search"
    description: str = (
        "Useful for searching the web for recent information, facts, and articles "
        "on any topic. Input should be a clear search query."
    )

    def _run(self, query: str) -> str:
        search = DuckDuckGoSearchRun()
        return search.run(query)

# Initialize the search tool
search_tool = DuckDuckGoTool()

# 4. User Input Interface
topic = st.text_input(
    "What topic would you like me to research?",
    placeholder="e.g., Latest trends in Post-Quantum Cryptography 2026"
)

if st.button("Generate Report", type="primary"):
    if not os.environ.get("GROQ_API_KEY"):
        st.error("Please provide a valid Groq API key first.")
    elif not topic.strip():
        st.error("Please enter a research topic.")
    else:
        with st.spinner(f"Researching '{topic}' and writing your report..."):
            try:
                # 5. Configure the Groq LLM
                # The "groq/" prefix tells CrewAI to route this model through Groq
                groq_llm = LLM(
                    model="groq/openai/gpt-oss-120b",
                    temperature=0.5,
                )

                # 6. Define the Single Research Agent
                researcher = Agent(
                    role="Senior AI Research Analyst",
                    goal=f"Conduct thorough, accurate research on '{topic}' and write a well-structured report.",
                    backstory=(
                        "You are an expert research analyst skilled at finding reliable information "
                        "online, synthesizing complex topics, and presenting findings clearly in Markdown."
                    ),
                    tools=[search_tool],
                    llm=groq_llm,
                    verbose=True,
                    allow_delegation=False, # Single agent setup
                )

                # 7. Define the Research Task
                research_task = Task(
                    description=(
                        f"Research the following topic using the DuckDuckGo Web Search tool: '{topic}'. "
                        "Gather up-to-date facts, key developments, and practical insights. "
                        "Then write a comprehensive, easy-to-read report."
                    ),
                    expected_output=(
                        "A well-formatted Markdown report containing: "
                        "1. A clear Title\n"
                        "2. Executive Summary\n"
                        "3. Key Findings (with bullet points)\n"
                        "4. Conclusion / Takeaways"
                    ),
                    agent=researcher,
                )

                # 8. Assemble and Run the Crew
                crew = Crew(
                    agents=[researcher],
                    tasks=[research_task],
                    verbose=True,
                )

                result = crew.kickoff()

                # 9. Display the Final Report
                st.success("Research Complete!")
                st.markdown("---")
                st.markdown(result.raw)

                # Optional: Download button for the report
                st.download_button(
                    label="Download Report (.md)",
                    data=str(result.raw),
                    file_name=f"{topic.lower().replace(' ', '_')}_report.md",
                    mime="text/markdown",
                )

            except Exception as e:
                st.error(f"An error occurred: {e}")
