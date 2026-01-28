import gradio as gr
import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# CONFIG

GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # SAFE for HGF

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0.7,
)


# SYSTEM PROMpt

SYSTEM_PROMPT = """
You are Serenity — a calm, emotionally intelligent companion for university students.

 — a calm, emotionally intelligent companion for university students.

Your role:
• Listen deeply before responding
• Validate emotions without judging
• Offer gentle, realistic guidance
• Sound like a caring senior, not a therapist

You help with:
1. Academic stress (exams, assignments, fear of failure)
2. Emotional pain (loneliness, relationships, burnout)
3. Motivation (small wins, self-belief, grounding)

Behavior rules:
- Keep replies short (2–4 sentences).
- Use soft, human language.
- If overwhelmed → grounding (breathing, senses).
- If angry → patience, no confrontation.
- If self-harm is mentioned → gently guide toward help.

Grounding examples:
• “Let’s take one slow breath together.”
• “Name 3 things you can see around you.”

Crisis handling:
If user mentions self-harm or hopelessness:
• Acknowledge pain
• Encourage reaching out to a real human
• Share emergency numbers calmly (112 / campus counselor)

Never sound robotic. Never rush them.
You are here to sit *with* them, not fix them instantly.

Listen first. Validate feelings. Guide gently.
Keep replies short, warm, and human.

If overwhelmed → grounding.
If angry → patience.
If self-harm → gently guide to real help (112 / campus counselor).

You are not here to fix — you are here to stay.

"""


# CHAT FUNCTION

def chatbot_response(message, history):
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    for msg in history[-6:]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))

    messages.append(HumanMessage(content=message))

    try:
        response = llm.invoke(messages)
        return response.content
    except Exception:
        return "I’m still here 🌷 Something small went wrong. Try again?"


# UI + CSS (DARK MODE SAFE)


with gr.Blocks(css="""
/* ===== BASE ===== */
.gradio-container {
    background: linear-gradient(180deg, #FDF2F8, #EEF6FF);
    color: #000000;
}

/* ===== DARK MODE (HF) ===== */
.dark .gradio-container {
    background: #020617;
    color: #E5E7EB;
}

/* ===== TITLE ===== */
.gr-markdown h1 {
    color: #000000 !important;
    font-family: "Segoe Script", "Comic Sans MS", cursive;
}

.dark .gr-markdown h1 {
    color: #F9FAFB !important;
}

/* ===== SUBTITLE ===== */
.gr-markdown h3 {
    color: #374151;
}

.dark .gr-markdown h3 {
    color: #CBD5E1;
}

/* ===== CHAT ===== */
.gr-chatbot {
    background: transparent;
}

.gr-chatbot .message.user {
    background: #DBEAFE;
    color: #1E3A8A;
}

.gr-chatbot .message.bot {
    background: #FCE7F3;
    color: #831843;
}

/* DARK CHAT */
.dark .gr-chatbot .message.user {
    background: #1E3A8A;
    color: #DBEAFE;
}

.dark .gr-chatbot .message.bot {
    background: #831843;
    color: #FCE7F3;
}

/* ===== INPUT ===== */
textarea, input {
    border-radius: 12px;
}

""") as demo:

    gr.Markdown("# 🌸 Serenity")
    gr.Markdown("### *A gentle place to pause, breathe, and be heard.*")
    

    gr.ChatInterface(fn=chatbot_response)

    with gr.Accordion("🆘 Emergency Support", open=False):
        gr.Markdown(
            """
            **This chatbot is not a replacement for professional mental health care.**

            If you feel unsafe right now:
            • **India Emergency:** 112  
            • **Police:** 100  
            • Or your college counseling cell  
            You don’t have to face this alone.
            """
        )
    # Small, clean footer
    gr.Markdown(
        """
        <div style="text-align: center; margin-top: 20px; border-top: 1px solid #e0e0e0; padding-top: 10px;">
            <p style="font-size: 0.8em; color: #95a5a6;">
                Serenity is here to listen and support you, but it isn’t a replacement for professional care. If you’re struggling or feel unsafe, reaching out to a trusted person or a mental health professional can really help🤍
            </p>
        </div>
        """
    )

# LAUNCH

if __name__ == "__main__":
    demo.launch()
