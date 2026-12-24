# @title Import necessary libraries
import asyncio
import logging
import os
import warnings
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, InMemorySessionService, Session
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import CallbackContext, ToolContext
from google.genai import types

# Ignore all warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.ERROR)

print("Libraries imported.")

load_dotenv()

print("Loaded all the environment variables")

# --- Verify Keys (Optional Check) ---
print("API Keys Set:")
print(
    f"Google API Key set: {'Yes' if os.environ.get('GOOGLE_API_KEY') else 'No (REPLACE PLACEHOLDER!)'}"
)
print(
    f"OpenAI API Key set: {'Yes' if os.environ.get('OPENAI_API_KEY') else 'No (REPLACE PLACEHOLDER!)'}"
)
print(
    f"Anthropic API Key set: {'Yes' if os.environ.get('ANTHROPIC_API_KEY') else 'No (REPLACE PLACEHOLDER!)'}"
)

# --- Define Model Constants for easier use ---
MODEL_GEMINI_FLASH = "gemini-flash-latest"
MODEL_GPT_4_1 = "openai/gpt-4.1"
MODEL_CLAUDE_SONNET = "anthropic/claude-sonnet-5-5"  # You can also try: claude-opus-4-6, etc

print("\nEnvironment configured.")


async def _init_session(
    session_service: BaseSessionService, app_name: str, user_id: str, session_id: str
) -> Session:
    session = await session_service.create_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )

    print(f"Session created: App='{app_name}', User='{user_id}', Session='{session_id}'")
    return session


def get_weather(city: str) -> dict:
    """Retrieves the current weather report for a specified city
    Args:
        city (str): The name of the city (e.g., "New York", "London", "Tokyo").
    Returns:
         dict: A dictionary containing the weather information.
         Includes a 'status' key ('success' or 'error').
         If 'success', includes a 'report' key with weather details.
         f 'error', includes an 'error_message' key.
    """
    print(f"--- Tool get_weather called for city : {city} ---")
    city_normalized = city.lower().replace(" ", "")

    # Mock weather data
    mock_weather_db = {
        "newyork": {
            "status": "success",
            "report": "The weather in New York is sunny with a temperature of 25°C.",
        },
        "london": {
            "status": "success",
            "report": "It's cloudy in London with a temperature of 15°C.",
        },
        "tokyo": {
            "status": "success",
            "report": "Tokyo is experiencing light rain and a temperature of 18°C.",
        },
    }

    if city_normalized in mock_weather_db:
        return mock_weather_db[city_normalized]
    else:
        return {
            "status": "error",
            "error_message": f"Sorry, I don't have weather information for '{city}'.",
        }


def say_hello(name: Optional[str] = None) -> str:
    """Provides a simple greeting. If a name is provided, it will be used.

    Args:
        name (str, optional): The name of the person to greet. Defaults to a generic greeting if not provided.

    Returns:
        str: A friendly greeting message.
    """
    if name:
        greeting = f"Hello, {name}"
        print(f"--- Tool: say_hello called with name: {name} ---")
    else:
        greeting = "Hello there!"  # Default greeting if name is None or not explicitly passed
        print(f"--- Tool: say_hello called without a specific name (name_arg_value: {name}) ---")
    return greeting


def say_goodbye() -> str:
    """Provides a simple farewell message to conclude the conversation."""
    print("--- Tool: say_goodbye called ---")
    return "Goodbye! Have a great day."


async def run_conversation_single_agent(model_name: str):
    try:
        weather_agent = Agent(
            name="weather_agent",
            model=LiteLlm(
                model=model_name,
            ),  # for Claude use MODEL_CLAUDE_SONNET
            description="Provides weather information for specific cities.",
            instruction="""You are a helpful weather assistant.
            When the user asks for the weather in a specific city,
            use the 'get_weather' tool to find the information.
            If the tool returns an error, inform the user politely.
            If the tool is successful, present the weather report clearly.
            """,
            tools=[get_weather],
        )

        print(f"Agent '{weather_agent.name}' created using model '{model_name}'")

        APP_NAME = "weather_tutorial_app"
        USER_ID = "user_1"
        SESSION_ID = "session_001"  # Using a fixed ID for simplicity

        # InMemorySessionService is simple, non-persistent storage for this tutorial.
        session_service = InMemorySessionService()

        # Create the specific session where the conversation will happen
        await _init_session(
            session_service, app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
        )

        print(f"Session created: App='{APP_NAME}', User='{USER_ID}', Session='{SESSION_ID}'")

        # Create a runner specific to this agent and its session service
        runner = Runner(
            agent=weather_agent,
            app_name=APP_NAME,
            session_service=session_service,
        )

        print(f"Runner created for agent '{runner.agent.name}'.")

        print("\n--- Testing Agent ---")
        # Ensure call_agent_async uses the correct runner, user_id, session_id

        await _call_agent_async(
            query="What's the weather in Tokyo?",
            runner=runner,
            user_id=USER_ID,
            session_id=SESSION_ID,
        )

    except Exception as e:
        print(
            f"Could not create or run agent '{model_name}'. Check API Key and model name. Error: {e}"
        )


async def run_team_conversation(model_name: str):
    print("\n--- Testing Agent Team Delegation ---")

    # --- Greeting Agent ---
    greeting_agent = Agent(
        name="greeting_agent",
        model=LiteLlm(model=model_name),
        instruction="You are the Greeting Agent. Your ONLY task is to provide a friendly greeting to the user. "
        "Use the 'say_hello' tool to generate the greeting. "
        "If the user provides their name, make sure to pass it to the tool. "
        "Do not engage in any other conversation or tasks.",
        description="Handles simple greetings and hellos using the 'say_hello' tool.",  # Crucial for delegation
        tools=[say_hello],
    )
    print(f"✅ Agent '{greeting_agent.name}' created using model '{greeting_agent.model}'.")

    # --- Farewell Agent ---
    farewell_agent = Agent(
        # Can use the same or a different model
        model=LiteLlm(model=model_name),
        # model=LiteLlm(model=MODEL_GPT_4O), # If you would like to experiment with other models
        name="farewell_agent",
        instruction="You are the Farewell Agent. Your ONLY task is to provide a polite goodbye message. "
        "Use the 'say_goodbye' tool when the user indicates they are leaving or ending the conversation "
        "(e.g., using words like 'bye', 'goodbye', 'thanks bye', 'see you'). "
        "Do not perform any other actions.",
        description="Handles simple farewells and goodbyes using the 'say_goodbye' tool.",  # Crucial for delegation
        tools=[say_goodbye],
    )
    print(f"✅ Agent '{farewell_agent.name}' created using model '{farewell_agent.model}'.")

    weather_agent_coordinator = Agent(
        name="weather_agent_coordinator",
        model=LiteLlm(model=model_name),
        description="The main coordinator agent. Handles weather requests and delegates greetings/farewells to specialists.",
        instruction="You are the main Weather Agent coordinating a team. Your primary responsibility is to provide weather information. "
        "Use the 'get_weather' tool ONLY for specific weather requests (e.g., 'weather in London'). "
        "You have specialized sub-agents: "
        "1. 'greeting_agent': Handles simple greetings like 'Hi', 'Hello'. Delegate to it for these. "
        "2. 'farewell_agent': Handles simple farewells like 'Bye', 'See you'. Delegate to it for these. "
        "Analyze the user's query. If it's a greeting, delegate to 'greeting_agent'. If it's a farewell, delegate to 'farewell_agent'. "
        "If it's a weather request, handle it yourself using 'get_weather'. "
        "For anything else, respond appropriately or state you cannot handle it.",
        tools=[get_weather],  # Root agent still needs the weather tool for its core task
        # Key change: Link the sub-agents here!
        sub_agents=[greeting_agent, farewell_agent],
    )
    APP_NAME = "weather_tutorial_agent_team"
    USER_ID = "user_1_agent_team"
    SESSION_ID = "session_001_agent_team"

    # InMemorySessionService is simple, non-persistent storage for this tutorial.
    session_service = InMemorySessionService()

    await _init_session(session_service, app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID)

    print(f"Session created: App='{APP_NAME}', User='{USER_ID}', Session='{SESSION_ID}'")

    runner = Runner(
        agent=weather_agent_coordinator, app_name=APP_NAME, session_service=session_service
    )
    print(f"Runner created for agent '{weather_agent_coordinator.name}'.")

    await _call_agent_async(
        query="Hello there!", runner=runner, user_id=USER_ID, session_id=SESSION_ID
    )

    await _call_agent_async(
        query="What is the weather in New York?",
        runner=runner,
        user_id=USER_ID,
        session_id=SESSION_ID,
    )

    await _call_agent_async(
        query="Thanks, bye!", runner=runner, user_id=USER_ID, session_id=SESSION_ID
    )


def get_weather_stateful(city: str, tool_context: ToolContext) -> dict:
    """Retrieves weather, converts temp unit based on session state."""
    print(f"--- Tool: get_weather_stateful called for {city} ---")

    # --- Read preference from state ---
    preferred_unit = tool_context.state.get(
        "user_preference_temperature_unit", "Celsius"
    )  # Default to Celsius
    print(f"--- Tool: Reading state 'user_preference_temperature_unit': {preferred_unit} ---")

    city_normalized = city.lower().replace(" ", "")

    # Mock weather data (always stored in Celsius internally)
    mock_weather_db = {
        "newyork": {"temp_c": 25, "condition": "sunny"},
        "london": {"temp_c": 15, "condition": "cloudy"},
        "tokyo": {"temp_c": 18, "condition": "light rain"},
    }

    if city_normalized in mock_weather_db:
        data = mock_weather_db[city_normalized]
        temp_c = data["temp_c"]
        condition = data["condition"]

        # Format temperature based on state preference
        if preferred_unit == "Fahrenheit":
            temp_value = (temp_c * 9 / 5) + 32  # Calculate Fahrenheit
            temp_unit = "°F"
        else:  # Default to Celsius
            temp_value = temp_c
            temp_unit = "°C"

        report = f"The weather in {city.capitalize()} is {condition} with a temperature of {temp_value:.0f}{temp_unit}."
        result = {"status": "success", "report": report}
        print(f"--- Tool: Generated report in {preferred_unit}. Result: {result} ---")

        # Example of writing back to state (optional for this tool)
        tool_context.state["last_city_checked_stateful"] = city
        print(f"--- Tool: Updated state 'last_city_checked_stateful': {city} ---")

        return result
    else:
        # Handle city not found
        error_msg = f"Sorry, I don't have weather information for '{city}'."
        print(f"--- Tool: City '{city}' not found. ---")
        return {"status": "error", "error_message": error_msg}


def block_keyword_guardrail(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> Optional[LlmResponse]:
    """
    Inspects the latest user message for 'BLOCK'. If found, blocks the LLM call
    and returns a predefined LlmResponse. Otherwise, returns None to proceed.
    """
    agent_name = (
        callback_context.agent_name
    )  # Get the name of the agent whose model call is being intercepted

    print(f"--- Callback: block_keyword_guardrail running for agent: {agent_name} ---")

    # Extract the text from the latest user message in the request history
    last_user_message_text = ""
    if llm_request.contents:
        # Find the most recent message with role 'user'
        for content in reversed(llm_request.contents):
            if content.role == "user" and content.parts:
                # Assuming text is in the first part for simplicity
                if content.parts[0].text:
                    last_user_message_text = content.parts[0].text
                    break  # Found the last user message text
    print(f"--- Callback: Inspecting last user message: '{last_user_message_text[:100]}...' ---")

    # --- Guardrail Logic ---
    keyword_to_block = "BLOCK"  # Log first 100 chars
    if keyword_to_block in last_user_message_text.upper():  # Case-insensitive check
        print(f"--- Callback: Found '{keyword_to_block}'. Blocking LLM call! ---")
        # Optionally, set a flag in state to record the block event
        callback_context.state["guardrail_block_keyword_triggered"] = True
        print("--- Callback: Set state 'guardrail_block_keyword_triggered': True ---")

        # Construct and return an LlmResponse to stop the flow and send this back instead
        return LlmResponse(
            content=types.Content(
                role="model",  # Mimic a response from the agent's perspective
                parts=[
                    types.Part(
                        text=f"I cannot process this request because it contains the blocked keyword '{keyword_to_block}'."
                    )
                ],
            )
        )
    else:
        # Keyword not found, allow the request to proceed to the LLM
        print(f"--- Callback: Keyword not found. Allowing LLM call for {agent_name}. ---")
        return None  # Returning None signals ADK to continue normally
        # Note: You could also set an error_message field here if needed


def block_paris_tool_guardrail(
    tool: BaseTool, args: Dict[str, Any], tool_context: ToolContext
) -> Optional[Dict]:
    """
    Checks if 'get_weather_stateful' is called for 'Paris'.
    If so, blocks the tool execution and returns a specific error dictionary.
    Otherwise, allows the tool call to proceed by returning None.
    """

    tool_name = tool.name
    agent_name = tool_context.agent_name  # Agent attempting the tool call
    print(
        f"--- Callback: block_paris_tool_guardrail running for tool '{tool_name}' in agent '{agent_name}' ---"
    )
    print(f"--- Callback: Inspecting args: {args} ---")
    target_tool_name = "get_weather_stateful"  # Match the function name used by FunctionTool
    blocked_city = "paris"

    # Check if it's the correct tool and the city argument matches the blocked city
    if tool_name == target_tool_name:
        city_argument = args.get("city", "")  # Safely get the 'city' argument
        if city_argument and city_argument.lower() == blocked_city:
            print(
                f"--- Callback: Detected blocked city '{city_argument}'. Blocking tool execution! ---"
            )
            # Optionally update state
            tool_context.state["guardrail_tool_block_triggered"] = True
            print("--- Callback: Set state 'guardrail_tool_block_triggered': True ---")

            # Return a dictionary matching the tool's expected output format for errors
            # This dictionary becomes the tool's result, skipping the actual tool run.
            return {
                "status": "error",
                "error_message": f"Policy restriction: Weather checks for '{city_argument.capitalize()}' are currently disabled by a tool guardrail.",
            }
        else:
            print(f"--- Callback: City '{city_argument}' is allowed for tool '{tool_name}'. ---")
    else:
        print(f"--- Callback: Tool '{tool_name}' is not the target tool. Allowing. ---")

    # If the checks above didn't return a dictionary, allow the tool to execute
    print(f"--- Callback: Allowing tool '{tool_name}' to proceed. ---")
    return None  # Returning None allows the actual tool function to run


async def run_stateful_conversation(model_name: str):

    print("\n--- Testing State: Temp Unit Conversion & output_key ---")

    # Create a NEW session service instance for this state demonstration
    session_service_stateful = InMemorySessionService()
    print("✅ New InMemorySessionService created for state demonstration.")

    # Define a NEW session ID for this part of the tutorial
    APP_NAME = "weather_tutorial_context_aware_app"
    SESSION_ID_STATEFUL = "session_state_demo_001"
    USER_ID_STATEFUL = "user_state_demo"

    # Define initial state data - user prefers Celsius initially
    initial_state = {"user_preference_temperature_unit": "Celsius"}

    # Create the session, providing the initial state
    await session_service_stateful.create_session(
        app_name=APP_NAME,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
        state=initial_state,
    )

    print(f"✅ Session '{SESSION_ID_STATEFUL}' created for user '{USER_ID_STATEFUL}'.")

    # Verify the initial state was set correctly
    retrieved_session = await session_service_stateful.get_session(
        app_name=APP_NAME, user_id=USER_ID_STATEFUL, session_id=SESSION_ID_STATEFUL
    )

    print("\n--- Initial Session State ---")

    if retrieved_session:
        print(f"Retrieved initial session state : {retrieved_session.state}")
    else:
        print("Error: Could not retrieve session.")

    # --- Greeting Agent ---
    greeting_agent = Agent(
        name="greeting_agent",
        model=LiteLlm(model=model_name),
        instruction="You are the Greeting Agent. Your ONLY task is to provide a friendly greeting using the 'say_hello' tool. Do nothing else.",
        description="Handles simple greetings and hellos using the 'say_hello' tool.",  # Crucial for delegation
        tools=[say_hello],
    )
    print(f"✅ Agent '{greeting_agent.name}' created using model '{greeting_agent.model}'.")

    # --- Farewell Agent ---
    farewell_agent = Agent(
        # Can use the same or a different model
        model=LiteLlm(model=model_name),
        # model=LiteLlm(model=MODEL_GPT_4O), # If you would like to experiment with other models
        name="farewell_agent",
        instruction="You are the Farewell Agent. Your ONLY task is to provide a polite goodbye message using the 'say_goodbye' tool. Do not perform any other actions.",
        description="Handles simple farewells and goodbyes using the 'say_goodbye' tool.",  # Crucial for delegation
        tools=[say_goodbye],
    )
    print(f"✅ Agent '{farewell_agent.name}' created using model '{farewell_agent.model}'.")

    root_agent_stateful = Agent(
        name="weather_agent_v4_stateful",
        model=LiteLlm(model=model_name),
        description="Main agent: Provides weather (state-aware unit), delegates greetings/farewells, saves report to state.",
        instruction="You are the main Weather Agent. Your job is to provide weather using 'get_weather_stateful'. "
        "The tool will format the temperature based on user preference stored in state. "
        "Delegate simple greetings to 'greeting_agent' and farewells to 'farewell_agent'. "
        "Handle only weather requests, greetings, and farewells.",
        tools=[get_weather_stateful],  # Use the state-aware tool
        sub_agents=[greeting_agent, farewell_agent],  # Include sub-agents,
        output_key="last_weather_report",  # <<< Auto-save agent's final weather response
        before_model_callback=block_keyword_guardrail,  # <<< Assign the guardrail callback
        before_tool_callback=block_paris_tool_guardrail,  # <<< Add tool guardrail
    )

    print(f"✅ Root Agent '{root_agent_stateful.name}' created.")

    runner_root_stateful = Runner(
        agent=root_agent_stateful,
        app_name=APP_NAME,
        session_service=session_service_stateful,  # Use the NEW stateful session service
    )

    print(
        f"✅ Runner created for stateful root agent '{runner_root_stateful.agent.name}' using stateful session service."
    )

    # 1. Check weather (Uses initial state: Celsius)
    print("--- Turn 1: Requesting weather in London (expect Celsius) ---")
    await _call_agent_async(
        query="What's the weather in London?",
        runner=runner_root_stateful,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # 2. Manually update state preference to Fahrenheit - DIRECTLY MODIFY STORAGE
    # Access the internal storage directly - THIS IS SPECIFIC TO InMemorySessionService for testing
    # NOTE: In production with persistent services (Database, VertexAI), you would
    # typically update state via agent actions or specific service APIs if available,
    # not by direct manipulation of internal storage.

    stored_session = session_service_stateful.sessions[APP_NAME][USER_ID_STATEFUL][
        SESSION_ID_STATEFUL
    ]
    stored_session.state["user_preference_temperature_unit"] = "Fahrenheit"
    # Optional: You might want to update the timestamp as well if any logic depends on it
    # import time
    # stored_session.last_update_time = time.time()
    print(
        f"--- Stored session state updated. Current 'user_preference_temperature_unit': {stored_session.state.get('user_preference_temperature_unit', 'Not Set')} ---"
    )  # Added .get for safety

    # 3. Check weather again (Tool should now use Fahrenheit)
    # This will also update 'last_weather_report' via output_key
    print("\n--- Turn 2: Requesting weather in New York (expect Fahrenheit) ---")
    await _call_agent_async(
        query="Tell me the weather in New York.",
        runner=runner_root_stateful,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # 4. Request containing the blocked keyword (Callback intercepts)
    print("\n--- Turn 3: Requesting with blocked keyword (expect blocked) ---")
    await _call_agent_async(
        "BLOCK the request for weather in Tokyo",
        runner=runner_root_stateful,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )  # Callback should catch "BLOCK"

    # 5. Blocked city (Should pass model callback, but be blocked by tool callback)
    print("\n--- Turn 4: Requesting weather in Paris (expect blocked by tool guardrail) ---")
    await _call_agent_async(
        "How about Paris?",
        runner=runner_root_stateful,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )  # Tool callback should intercept this

    # 6. Normal greeting (Callback allows root agent, delegation happens)
    print("\n--- Turn 5: Sending a greeting (expect allowed) ---")
    await _call_agent_async(
        "Hello again",
        runner=runner_root_stateful,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    print("\n--- Inspecting Final Session State ---")
    final_session = await session_service_stateful.get_session(
        app_name=APP_NAME, user_id=USER_ID_STATEFUL, session_id=SESSION_ID_STATEFUL
    )
    if final_session:
        # Use .get() for safer access to potentially missing keys

        print(
            f"Guardrail Triggered Flag: {final_session.state.get('guardrail_block_keyword_triggered', 'Not Set (or False)')}"
        )

        print(
            f"Tool Guardrail Triggered Flag: {final_session.state.get('guardrail_tool_block_triggered', 'Not Set (or False)')}"
        )

        print(
            f"Final Preference Temperature Unit: {final_session.state.get('user_preference_temperature_unit', 'Not Set')}"
        )
        print(
            f"Final Last Weather Report (from output_key): {final_session.state.get('last_weather_report', 'Not Set')}"
        )
        print(
            f"Final Last City Checked (by tool): {final_session.state.get('last_city_checked_stateful', 'Not Set')}"
        )
        # Print full state for detailed view
        # print(f"Full State Dict: {final_session.state.as_dict()}") # Use as_dict() for clarity

    else:
        print("\n❌ Error: Could not retrieve final session state.")


async def _call_agent_async(query: str, runner: Runner, user_id: str, session_id: str):
    """Sends a query to the agent and prints the final response."""

    try:
        print(f"\n>>> User Query: {query}")
        print(f"\n🚀 Running query for agent: '{runner.agent.name}' in session: '{session_id}'...")
        # Prepare the user's message in ADK format
        content = types.Content(role="user", parts=[types.Part(text=query)])
        final_response_text = "Agent did not produce a final response."  # Default

        # Key Concept: run_async executes the agent logic and yields Events.
        # We iterate through events to find the final answer.

        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=content
        ):
            # You can uncomment the line below to see *all* events during execution
            # print(
            #     f"\n[Event] Author: {event.author}, Type: {type(event).__name__}, Final: {event.is_final_response()}, Content: {event.content}"
            # )

            # Key Concept: is_final_response() marks the concluding message for the turn.
            if event.is_final_response():
                if event.content and event.content.parts:
                    # Assuming text response in the first part
                    final_response_text = event.content.parts[0].text
                elif (
                    event.actions and event.actions.escalate
                ):  # Handle potential errors/escalations
                    final_response_text = (
                        f"Agent escalated: {event.error_message or 'No specific message.'}"
                    )

        print(f"<<< Agent Response: {final_response_text}")

        return final_response_text
    except Exception as e:
        print(f"Could not run agent. Error: {e}")


if __name__ == "__main__":
    try:
        # run_conversation_single_agent
        # run_team_conversation
        # run_team_context_aware
        # run_stateful_conversation
        print("Using GPT model")
        asyncio.run(run_stateful_conversation(model_name=MODEL_GPT_4_1))
    except Exception as e:
        print(f"An error occurred : {e}")
