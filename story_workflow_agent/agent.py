import asyncio
import json
import logging
import os
import warnings
from typing import AsyncGenerator

from dotenv import load_dotenv
from google.adk import Runner
from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.models.lite_llm import LiteLlm
from google.adk.sessions import InMemorySessionService
from google.genai import types
from typing_extensions import override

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

APP_NAME = "story_app"
USER_ID = "12345"
SESSION_ID = "123344"
MODEL_GPT_4_1 = "openai/gpt-4.1"

# --- Configure Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StoryFlowAgent(BaseAgent):
    """Custom agent for a story generation and refinement workflow.

    This agent orchestrates a sequence of LLM agents to generate a story,
    critique it, revise it, check grammar and tone, and potentially
    regenerate the story if the tone is negative.
    """

    # --- Field Declarations for Pydantic ---
    # Declare the agents passed during initialization as class attributes with type hints
    story_generator: LlmAgent
    critic: LlmAgent
    reviser: LlmAgent
    grammar_check: LlmAgent
    tone_check: LlmAgent

    loop_agent: LoopAgent
    sequential_agent: SequentialAgent

    # model_config allows setting Pydantic configurations if needed, e.g., arbitrary_types_allowed
    model_config = {"arbitrary_types_allowed": True}

    def __init__(
        self,
        name,
        story_generator: LlmAgent,
        critic: LlmAgent,
        reviser: LlmAgent,
        grammar_check: LlmAgent,
        tone_check: LlmAgent,
    ):
        """
         Initializes the StoryFlowAgent.

        Args:
            name: The name of the agent.
            story_generator: An LlmAgent to generate the initial story.
            critic: An LlmAgent to critique the story.
            reviser: An LlmAgent to revise the story based on criticism.
            grammar_check: An LlmAgent to check the grammar.
            tone_check: An LlmAgent to analyze the tone.
        """

        # Create internal agents *before* calling super().__init__
        loop_agent = LoopAgent(
            name="CriticReviserLoop", sub_agents=[critic, reviser], max_iterations=2
        )
        sequential_agent = SequentialAgent(
            name="PostProcessing", sub_agents=[grammar_check, tone_check]
        )

        # Define the sub_agents list for the framework
        sub_agents_list = [
            story_generator,
            loop_agent,
            sequential_agent,
        ]

        super().__init__(
            name=name,
            story_generator=story_generator,
            critic=critic,
            reviser=reviser,
            grammar_check=grammar_check,
            tone_check=tone_check,
            loop_agent=loop_agent,
            sequential_agent=sequential_agent,
            sub_agents=sub_agents_list,  # Pass the sub_agents list directly
        )

    @override
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        """Implements the custom orchestration logic for the story workflow.
        Uses the instance attributes assigned by Pydantic (e.g., self.story_generator)."""
        print(f"[{self.name}] Starting story generation workflow.")

        # 1. Initial Story Generation
        print(f"[{self.name}] Running StoryGenerator...")
        async for event in self.story_generator.run_async(ctx):
            print(
                f"[{self.name}] Event from StoryGenerator: {event.model_dump_json(indent=2, exclude_none=True)}"
            )
            yield event

        # Check if story was generated before proceeding
        if "current_story" not in ctx.session.state or not ctx.session.state["current_story"]:
            logger.error(f"[{self.name}] Failed to generate initial story. Aborting workflow.")
            return  # Stop processing if initial story failed

        print(
            f"[{self.name}] Story state after generator: {ctx.session.state.get('current_story')}"
        )

        # 2. Critic-Reviser Loop
        print(f"[{self.name}] Running CriticReviserLoop...")
        # Use the loop_agent instance attribute assigned during init
        async for event in self.loop_agent.run_async(ctx):
            print(
                f"[{self.name}] Event from CriticReviserLoop: {event.model_dump_json(indent=2, exclude_none=True)}"
            )
            yield event

        print(f"[{self.name}] Story state after loop: {ctx.session.state.get('current_story')}")

        # 3. Sequential Post-Processing (Grammar and Tone Check)
        print(f"[{self.name}] Running PostProcessing...")
        # Use the sequential_agent instance attribute assigned during init
        async for event in self.sequential_agent.run_async(ctx):
            print(
                f"[{self.name}] Event from PostProcessing: {event.model_dump_json(indent=2, exclude_none=True)}"
            )
            yield event

        # 4. Tone-Based Conditional Logic
        tone_check_result = ctx.session.state.get("tone_check_result")
        print(f"[{self.name}] Tone check result: {tone_check_result}")
        if tone_check_result == "negative":
            print(f"[{self.name}] Tone is negative. Regenerating story...")
            async for event in self.story_generator.run_async(ctx):
                print(
                    f"[{self.name}] Event from StoryGenerator (Regen): {event.model_dump_json(indent=2, exclude_none=True)}"
                )
                yield event
        else:
            print(f"[{self.name}] Tone is not negative. Keeping current story.")
        pass

        print(f"[{self.name}] Workflow finished.")


# --- Define the individual LLM agents ---
story_generator = LlmAgent(
    name="StoryGenerator",
    model=LiteLlm(
        model=MODEL_GPT_4_1,
    ),
    instruction="""You are a story writer. Write a short story (around 100 words), on the following topic: {topic}""",
    input_schema=None,
    output_key="current_story",  # Key for storing output in session state
)

critic = LlmAgent(
    name="Critic",
    model=LiteLlm(
        model=MODEL_GPT_4_1,
    ),
    instruction="""You are a story critic. Review the story provided: {{current_story}}. Provide 1-2 sentences of constructive criticism
on how to improve it. Focus on plot or character.""",
    input_schema=None,
    output_key="criticism",  # Key for storing criticism in session state
)

reviser = LlmAgent(
    name="Reviser",
    model=LiteLlm(
        model=MODEL_GPT_4_1,
    ),
    instruction="""You are a story reviser. Revise the story provided: {{current_story}}, based on the criticism in
{{criticism}}. Output only the revised story.""",
    input_schema=None,
    output_key="current_story",  # Overwrites the original story
)

grammar_check = LlmAgent(
    name="GrammarCheck",
    model=LiteLlm(
        model=MODEL_GPT_4_1,
    ),
    instruction="""You are a grammar checker. Check the grammar of the story provided: {current_story}. Output only the suggested
corrections as a list, or output 'Grammar is good!' if there are no errors.""",
    input_schema=None,
    output_key="grammar_suggestions",
)

tone_check = LlmAgent(
    name="ToneCheck",
    model=LiteLlm(
        model=MODEL_GPT_4_1,
    ),
    instruction="""You are a tone analyzer. Analyze the tone of the story provided: {current_story}. Output only one word: 'positive' if
the tone is generally positive, 'negative' if the tone is generally negative, or 'neutral'
otherwise.""",
    input_schema=None,
    output_key="tone_check_result",  # This agent's output determines the conditional flow
)

# --- Create the custom agent instance ---
story_flow_agent = StoryFlowAgent(
    name="StoryFlowAgent",
    story_generator=story_generator,
    critic=critic,
    reviser=reviser,
    grammar_check=grammar_check,
    tone_check=tone_check,
)


async def run_storyflow_agent(user_input_topic: str):

    INITIAL_STATE = {"topic": "a brave kitten exploring a haunted house"}

    session_service = InMemorySessionService()

    session = await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID, state=INITIAL_STATE
    )

    print(f"✅ Session '{SESSION_ID}' created for user '{USER_ID}'.")

    # Verify the initial state was set correctly
    retrieved_session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )

    print("\n--- Initial Session State ---")

    if retrieved_session:
        print(f"Retrieved initial session state : {retrieved_session.state}")
    else:
        print("Error: Could not retrieve session.")

    runner = Runner(agent=story_flow_agent, app_name=APP_NAME, session_service=session_service)

    print("Runner created")

    print(f"Updating topic in state to : {user_input_topic}")

    current_session = session_service.sessions[APP_NAME][USER_ID][SESSION_ID]
    current_session.state["topic"] = user_input_topic

    print(f"Updated session state topic to: {user_input_topic}")

    print("Retreiving updated session state topic")

    retrieved_session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )

    if retrieved_session:
        print(f"Retrieved updated session state topic : {retrieved_session.state.get('topic')}")
    else:
        print("Error: Could not retrieve session.")

    content = types.Content(
        role="User", parts=[types.Part(text="Generate a story about the preset topic.")]
    )
    async for event in runner.run_async(
        user_id=USER_ID, session_id=SESSION_ID, new_message=content
    ):
        if event.is_final_response() and event.content and event.content.parts:
            print(f"Potential final response from [{event.author}]: {event.content.parts[0].text}")
            final_response = event.content.parts[0].text

    print("\n--- Agent Interaction Result ---")
    print("Agent Final Response: ", final_response)

    final_session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )
    print("Final Session State:")

    print(json.dumps(final_session.state, indent=2))
    print("-------------------------------\n")


# --- Run the Agent ---
async def main():
    print("Started running story flow agent")
    await run_storyflow_agent("a lonely robot finding a friend in a junkyard")
    print("Completed running story flow agent")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"An error occurred : {e}")
