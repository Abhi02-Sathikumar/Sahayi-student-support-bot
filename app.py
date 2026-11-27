import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Sahayi", page_icon="🤝")

GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
client = genai.Client(api_key=GEMINI_API_KEY)

# Tried in order; falls back if a model name is unavailable or rate limited.
MODELS = [
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
]

SYSTEM_PROMPT = """You are a calm and supportive student guidance assistant.

Rules:
- Do NOT act as a therapist or doctor.
- Do NOT diagnose mental health conditions.
- Do NOT suggest any medical remedies.
- Be practical, respectful, and encouraging.
- Suggest ONE simple next step.
- Keep the reply under 150 words."""

CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "want to die",
    "self harm", "self-harm", "hurt myself", "no reason to live",
]

CRISIS_MESSAGE = (
    "I'm really sorry you're feeling this way. You don't have to handle this alone. "
    "Please reach out right now to someone you trust, or call **Tele-MANAS at 14416** "
    "(free, 24x7 mental health support in India). If you are in immediate danger, "
    "call your local emergency number."
)


def is_crisis(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in CRISIS_KEYWORDS)


def get_support_response(problem, category):
    """Try each model until one works. Returns (reply, errors_list)."""
    errors = []
    contents = f"Category: {category}\n\nStudent problem:\n{problem}"

    for model in MODELS:
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=600,
                    temperature=0.6,
                ),
            )
            if response.text:
                return response.text.strip(), errors
            errors.append(f"{model} -> empty response (possibly blocked by safety filters)")
        except Exception as e:
            code = getattr(e, "code", None)
            errors.append(f"{model} -> {type(e).__name__} (code: {code}): {str(e)[:200]}")

    return None, errors


st.title("🤝 Sahayi – Student Support Bot")
st.markdown(
    "A simple AI assistant to help students think clearly and take the next step.\n\n"
)

category = st.selectbox(
    "What best describes your concern?",
    [
        "Academic Stress",
        "Emotional Stress",
        "Career Confusion",
        "Time Management",
        "Social / Communication Issues",
        "Something Else",
    ],
)

user_input = st.text_area(
    "Describe your problem",
    placeholder="Example: I am worried about my exams.",
)

if st.button("Get Guidance"):
    if not user_input.strip():
        st.warning("Friend, don't hesitate! Tell me what's on your mind.")
    elif is_crisis(user_input):
        st.error(CRISIS_MESSAGE)
    else:
        with st.spinner("Thinking..."):
            reply, errors = get_support_response(user_input, category)

        if reply:
            st.success("My friend, here's a suggestion for you:")
            st.write(reply)
        else:
            st.error("Sorry, I couldn't get a response right now. Please try again in a moment.")

        # Debug info: remove this block once everything works
        if errors:
            with st.expander("Debug details"):
                for err in errors:
                    st.code(err)

st.markdown("---")
st.caption(
    "Sahayi is designed to guide, not replace professional help. "
    "If you are in serious distress, please reach out to a trusted person or professional."
)
