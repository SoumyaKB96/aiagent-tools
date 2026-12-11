from dotenv import load_dotenv
from pydantic import BaseModel

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
#from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.agents import create_agent
from langchain.tools import tool
from datetime import datetime
from tools import search_web, read_webpage

from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]
    

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser = PydanticOutputParser(pydantic_object=ResearchResponse)





tools = [read_webpage, search_web]

chat_history = []

agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "Step 1: Call search_web to get URLs. "
            "Step 2: Call read_webpage on the best URL. Then answer."
        ),
        response_format=ResearchResponse,  # Remove this line if you only want plain text back
    )

while True:

    query = input("Ask Anything (or exit) ").strip()
    if query.lower() in {"exit", "quit"}:
        break
    chat_history.append({"role": "user", "content": query})

    print("Thinking...", flush=True)

    # Stream each step as it happens instead of waiting for invoke()
    for step in agent.stream({"messages": chat_history}, stream_mode="updates"):
        for node_name, update in step.items():
            # 1. Print tool calls & tool outputs as they execute
            if "messages" in update:
                for msg in update["messages"]:
                    chat_history.append(msg)
                    if msg.type == "ai" and getattr(msg, "tool_calls", None):
                        for tc in msg.tool_calls:
                            print(f"🔍 Calling [{tc['name']}] with {tc['args']}...", flush=True)
                    elif msg.type == "tool":
                        print(f"✅ [{msg.name}] finished ({len(msg.content)} chars)", flush=True)

    if "structured_response" in update:
                structured = update["structured_response"]
                print("\n=== FINAL RESPONSE ===")
                print("Topic:", structured.topic)
                print("Summary:", structured.summary)
                print("Sources:", structured.sources)
                print("Tools Used:", structured.tools_used)
    
    # response = agent.invoke({
    #     "messages": chat_history
    # })

    # chat_history = response["messages"]

    # structured_data: ResearchResponse = response["structured_response"]
    # print("\n--- Structured Output ---")
    # print("\nTopic:", structured_data.topic)
    # print("\nSummary:", structured_data.summary)
    # print("\nSources:", structured_data.sources)
    # print("\nTools Used:", structured_data.tools_used)

#

#print("\nRaw date:", response)

# for msg in response["messages"]:
#     if msg.type == "tool":
#         print(f"\n=== TOOL OUTPUT: {msg.name} ===")
#         print(msg.content)



