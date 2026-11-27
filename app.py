import streamlit as st
from huggingface_hub import InferenceClient

st.set_page_config(page_title="Sahayi", page_icon="🤝")

HF_TOKEN = st.secrets["HF_TOKEN"]

# Tried in order. Non-gated models first so it works even without Llama license access.
MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "HuggingFaceTB/SmolLM3-3B",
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
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Category: {category}\n\nStudent problem:\n{problem}",
        },
    ]

    for model in MODELS:
        try:
            client = InferenceClient(model=model, token=HF_TOKEN)
            response = client.chat_completion(
                messages=messages,
                max_tokens=250,
                temperature=0.6,
            )
            return response.choices[0].message.content.strip(), errors
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            errors.append(f"{model} -> {type(e).__name__} (status: {status}): {str(e)[:200]}")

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
