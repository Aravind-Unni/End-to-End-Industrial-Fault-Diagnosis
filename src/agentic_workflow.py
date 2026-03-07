import os
import ssl
import time
import threading
import asyncio
from dotenv import load_dotenv
from supabase import create_client, Client
import sendgrid
from sendgrid.helpers.mail import Mail, Email, To, Content
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import SystemMessage, HumanMessage

# Bypass SSL verification for local dev if needed
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Load Environment Variables
load_dotenv(dotenv_path='../.env')

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
SENDGRID_API_KEY = os.getenv("SENDGRID_API_KEY")

SENDER_EMAIL = "cb.sc.p2dsc24003@cb.students.amrita.edu"
RECEIVER_EMAIL = "bearingalerttest@gmail.com"

# Initialize Supabase and LLM
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1)


# --- 1. DEFINE THE TOOLS ---
@tool
def log_to_supabase_tool(machine_id: str, fault_class: str, severity_level: str, critical_frequency_hz: float, confidence_score: float, agent_action_taken: str, full_llm_report: str) -> str:
    """ALWAYS use this tool to log the diagnostic event to the Supabase database after analyzing the fault."""
    try:
        print(f"\n[SUPABASE] 🗄️ Logging {fault_class}...")
        
        # THE FIX: Force cast variables to standard Python types to prevent silent JSON serialization crashes
        supabase.table("diagnostic_logs").insert({
            "machine_id": str(machine_id), 
            "fault_class": str(fault_class), 
            "severity_level": str(severity_level),
            "critical_frequency_hz": float(critical_frequency_hz), 
            "confidence_score": float(confidence_score),
            "agent_action_taken": str(agent_action_taken), 
            "full_llm_report": str(full_llm_report)
        }).execute()
        return "[SUPABASE] ✅ Logged successfully."
    except Exception as e:
        return f"[SUPABASE ERROR] ❌ {str(e)}"

@tool
def send_email_alert_tool(machine_id: str, severity: str, report_body: str) -> str:
    """ONLY use this tool to dispatch an email IF the severity level is 'Developed' or 'Critical'."""
    subject = f"URGENT: {severity} Bearing Fault Detected on {machine_id}"
    
    def dispatch():
        try:
            print(f"\n[EMAIL] 📧 Dispatching alert to {RECEIVER_EMAIL}...")
            sg = sendgrid.SendGridAPIClient(api_key=SENDGRID_API_KEY)
            mail = Mail(Email(SENDER_EMAIL), To(RECEIVER_EMAIL), subject, Content("text/plain", report_body)).get()
            response = sg.client.mail.send.post(request_body=mail)
            print(f"[EMAIL] ✅ SendGrid Status: {response.status_code}")
        except Exception as e:
            print(f"\n[EMAIL ERROR] ❌ {str(e)}\n")
            
    # Fire and forget in a background thread
    threading.Thread(target=dispatch).start()
    return f"Email dispatched in background for {machine_id}."


# --- 2. SETUP THE EXPLICIT LANGGRAPH STATE MACHINE ---
tools = [log_to_supabase_tool, send_email_alert_tool]

# THE FIX: Provided explicit instructions so the LLM doesn't invent tools or get confused about its output format
system_prompt ="""You are an AI Maintenance Agent diagnosing industrial bearing faults.
Generate a concise, 3-line diagnostic report for the following anomaly:

Machine: {machine_id}
Fault Class: {predicted_label}
Severity: {severity}
Frequency: {exact_freq:.2f} Hz
Physical Context: {physics}

FORMAT YOUR ANSWER EXACTLY LIKE THIS:
Summary: [{predicted_label}] isolated at Critical Frequency of [{exact_freq:.2f}] Hz.
Cause: [1-sentence physical root cause].
SOP: Safety: [LOTO steps] | Tools: [Tools needed] | Action: [Resolution steps] | Downtime: [Estimate].
"""

# A. Bind the tools to the LLM so it knows what it is allowed to call
llm_with_tools = llm.bind_tools(tools)

# B. Define the State (The memory of the graph)
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# C. Define the Nodes (The "Doers")
def agent_node(state: AgentState):
    """This node passes the current state to the LLM and gets a response."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# D. Build the Graph
workflow = StateGraph(AgentState)

# E. Add the Nodes to the graph
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(tools)) # LangGraph's built-in tool execution node

# F. Add Edges & Conditional Routing
workflow.add_edge(START, "agent")
# Conditional Edge: If the LLM output contains a tool call, route to "tools". Otherwise, route to END.
workflow.add_conditional_edges("agent", tools_condition) 
workflow.add_edge("tools", "agent") # After a tool runs, route back to the LLM to observe the result

# Compile the final graph
app = workflow.compile()


# --- 3. EXECUTE THE WORKFLOW ---
async def trigger_agentic_pipeline_async(machine_id, predicted_label, exact_freq, confidence):
    """
    Asynchronous wrapper for the explicitly built LangGraph application.
    """
    print(f"\n[AGENT] 🤖 Async Copilot waking up for {machine_id}...")
    
    # Initialize the state with the system instructions and human data
    initial_messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Machine: {machine_id} | Class: {predicted_label} | Freq: {round(exact_freq, 2)} Hz | Confidence: {round(confidence, 2)}")
    ]
    
    for attempt in range(4):
        try:
            # We now invoke 'app' instead of the prebuilt 'agent_executor'
            response = await app.ainvoke(
                {"messages": initial_messages}
            )
            
            print(f"\n[AGENT] ✅ Async Pipeline Finished for {machine_id}.")
            
            # THE FIX: Deterministic Extraction & Deduplication
            final_report = ""
            for msg in reversed(response["messages"]):
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        if tc["name"] == "log_to_supabase_tool":
                            final_report = tc["args"].get("full_llm_report", "")
                            break
                if final_report:
                    break
            
            # Fallback if the tool argument was completely empty
            if not final_report or "no report" in final_report.lower():
                final_report = response["messages"][-1].content
            
            # If the 8B model panicked and pasted the report twice, we split it and only take the first instance.
            if final_report.count("Summary:") > 1:
                parts = final_report.split("Summary:")
                final_report = "Summary:" + parts[1].strip()
                
            return final_report.strip()
            
        except Exception as e:
            error_msg = str(e).lower()
            
            if "429" in error_msg or "rate limit" in error_msg or "too many" in error_msg:
                wait_time = 5 * (attempt + 1)
                print(f"\n[AGENT WARNING] ⏳ Groq API Rate Limit hit. Waiting {wait_time}s before retry (Attempt {attempt + 1}/3)...")
                await asyncio.sleep(wait_time)
            else:
                print(f"\n[AGENT ERROR] ⚠️ Pipeline failed: {str(e)}")
                return "Agent execution failed."
                
    return "Agent execution failed: Groq API Rate Limit exceeded after multiple retries."