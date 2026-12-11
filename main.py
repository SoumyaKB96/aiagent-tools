from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI

#from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
#from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.agents import create_agent
#from tools import search_tool, wiki_tool, save_tool
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]
    

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

search = DuckDuckGoSearchRun()

@tool
def search_tool(query: str) -> str:
    """Search the web for information."""
    return search.run(query)

tools = [search_tool]

query = input("What can I help you research? ")
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a research assistant. Use your search tools to gather accurate facts, "
        "and save the final summary if the user asks you to save it."
    ),
    response_format=ResearchResponse,  # Remove this line if you only want plain text back
)



response = agent.invoke({
    "messages": [{"role": "user", "content": query}]
})

structured = response["structured_response"]
print(structured.topic)
print(structured.summary)

