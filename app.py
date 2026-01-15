import streamlit as st
from huggingface_hub import InferenceClient


st.set_page_config(page_title="Sahayi", page_icon="🤝")


HF_TOKEN = st.secrets["HF_TOKEN"]

client = InferenceClient(
    "meta-llama/Meta-Llama-3-8B",
    token=HF_TOKEN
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
        "Something Else"
    ]
)


user_input = st.text_area(
    "Describe your problem",
    placeholder="Example: I am worried about my exams."
)


def get_support_response(problem, category):
    prompt = f"""
You are a calm and supportive student guidance assistant.

Rules:
- Do NOT act as a therapist or doctor.
- Do NOT diagnose mental health conditions.
- Do NOT suggest any medical remedies.
- Be practical, respectful, and encouraging.
- Suggest ONE simple next step.

Category: {category}

Student problem:
{problem}

Response:
"""

    response = client.text_generation(
        prompt,
        max_new_tokens=250,
        temperature=0.6
    )

    if isinstance(response, str):
        return response.strip()
    elif isinstance(response, dict) and "generated_text" in response:
        return response["generated_text"].strip()
    else:
        return str(response)


if st.button("Get Guidance"):
    if user_input.strip():
        with st.spinner("Thinking..."):
            reply = get_support_response(user_input, category)
            st.success("My friend, Here’s a suggestion for you:")
            st.write(reply)
    else:
        st.warning("Friend, Don't Hesitate! ")



st.markdown("---")
st.caption(
    "Sahayi is designed to guide, not replace professional help. "
    "If you are in serious distress, please reach out to a trusted person or professional."
)
