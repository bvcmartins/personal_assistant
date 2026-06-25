import streamlit as st
from langchain.prompts import PromptTemplate
# from langchain.llms import LlamaCpp
from langchain.chains import LLMChain
from typing import List, Union
from langchain.schema import (SystemMessage, HumanMessage, AIMessage)
from langchain_ollama import ChatOllama 
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.utilities import BraveSearchWrapper
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import Tool, tool
from dotenv import load_dotenv
import os

def init_page() -> None:
    st.set_page_config(
        page_title="Personal Coding Assistant"
    )
    st.header("Personal Coding Assistant")
    st.sidebar.title("Options")

def init_messages() -> None:
    clear_button = st.sidebar.button("Clear Conversation", key="clear")
    if clear_button or "messages" not in st.session_state:
        st.session_state.messages = [
            SystemMessage(
                content="You are a helpful AI assistant for coding. Reply your answer in markdown format.")
        ]
        st.session_state.costs = []

def get_answer(agent_executor, user_input: str, chat_history: list) -> str:
    result = agent_executor.invoke({
        "input": user_input,
        "chat_history": chat_history
    })
    return result["output"]

def find_role(message: Union[SystemMessage, HumanMessage, AIMessage]) -> str:
    """
    Identify role name from langchain.schema object.
    """
    if isinstance(message, SystemMessage):
        return "system"
    if isinstance(message, HumanMessage):
        return "user"
    if isinstance(message, AIMessage):
        return "assistant"
    raise TypeError("Unknown message type.")

def convert_langchainschema_to_dict(
        messages: List[Union[SystemMessage, HumanMessage, AIMessage]]) \
        -> List[dict]:
    """
    Convert the chain of chat messages in list of langchain.schema format to
    list of dictionary format.
    """
    return [{"role": find_role(message),
             "content": message.content
             } for message in messages]

def main() -> None:
    load_dotenv()

    # Create Brave Search wrapper
    search_wrapper = BraveSearchWrapper(api_key=os.environ["BRAVE_API_KEY"])

    # Create tool from wrapper
    @tool
    def brave_search(query: str) -> str:
        """Search the web using Brave Search for current information."""
        return search_wrapper.run(query)

    tools = [brave_search]

    #model = ChatOllama(model = "llama3.1:8b", temperature=0, base_url='http://host.docker.internal:11434')
    model = ChatOllama(model = "qwen3:32b", temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant with web search capabilities."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    agent = create_tool_calling_agent(model, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    init_page()
    init_messages()

    if user_input := st.chat_input("Input your question!"):
        with st.spinner("typing ..."):
            # Get chat history (excluding system message)
            chat_history = [msg for msg in st.session_state.messages if not isinstance(msg, SystemMessage)]
            answer = get_answer(agent_executor, user_input, chat_history)
        st.session_state.messages.append(HumanMessage(content=user_input))
        st.session_state.messages.append(AIMessage(content=answer))

    messages = st.session_state.get("messages", [])
    for message in messages:
        if isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)
        elif isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
    
if __name__=="__main__":
    main()
