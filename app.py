import streamlit as st
from huggingface_hub import InferenceClient

st.set_page_config(page_title="Sahayi", page_icon="🤝")

HF_TOKEN = st.secrets["HF_TOKEN"]

client = InferenceClient(
    model="meta-llama/Llama-3.1-8B-Instruct",  # Instruct model with a provider
    token=HF_TOKEN,
)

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

SYSTEM_PROMPT = """You are a calm and supportive student guidance assistant.

Rules:
- Do NOT act as a therapist or doctor.
- Do NOT diagnose mental health conditions.
- Do NOT suggest any medical remedies.
- Be practical, respectful, and encouraging.
- Suggest ONE simple next step.
- Keep the reply under 150 words."""


def get_support_response(problem, category):
    response = client.chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Category: {category}\n\nStudent problem:\n{problem}"},
        ],
        max_tokens=250,
        temperature=0.6,
    )
    return response.choices[0].message.content.strip()


if st.button("Get Guidance"):
    if user_input.strip():
        with st.spinner("Thinking..."):
            try:
                reply = get_support_response(user_input, category)
                st.success("My friend, here's a suggestion for you:")
                st.write(reply)
            except Exception as e:
                st.error("Sorry, I couldn't get a response right now. Please try again in a moment.")
                st.caption(f"Details: {type(e).__name__}")
    else:
        st.warning("Friend, don't hesitate! Tell me what's on your mind.")

st.markdown("---")
st.caption(
    "Sahayi is designed to guide, not replace professional help. "
    "If you are in serious distress, please reach out to a trusted person or professional."
)
