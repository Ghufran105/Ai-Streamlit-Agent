# 🔎 AI Research Agent

A beginner-friendly, single-agent AI research application built with **CrewAI**, **Groq (`openai/gpt-oss-120b`)**, **DuckDuckGo Search**, and **Streamlit**. Enter any topic, and the agent searches the web and generates a structured Markdown report that you can read and download.

## Features
- **Single-Agent Architecture:** Uses one CrewAI `Agent` equipped with a custom DuckDuckGo web search tool.
- **Fast LLM Inference:** Powered by Groq running `openai/gpt-oss-120b` via LiteLLM.
- **Cloud-Ready:** Designed to deploy directly from GitHub to Streamlit Community Cloud without any local setup.
- **Exportable Reports:** Download generated research reports directly as `.md` files.

## Project Structure
```text
ai-research-agent/
├── app.py              # Main Streamlit + CrewAI application
├── requirements.txt    # Compatible Python dependencies
└── README.md           # Project documentation
