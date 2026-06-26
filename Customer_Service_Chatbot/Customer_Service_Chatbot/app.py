import streamlit as st
from nlp_chatbot import get_bot_response

# 1. Configure the Web Page Layout
st.set_page_config(page_title="Customer Support Assistant", page_icon="🤖", layout="centered")

# 2. Add Visual Header Elements
st.title("🤖 Smart Customer Support Agent")
st.markdown("---")
st.write("Welcome to our automated customer assistance portal. Ask me about store hours, refunds, or shipment tracking details!")

# 3. Initialize Chat History in Session Memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. Display Existing Conversation Log
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. Handle Live User Input Sentences
if user_query := st.chat_input("Type your question here..."):
    
    # Render the user's message bubble
    with st.chat_message("user"):
        st.markdown(user_query)
    
    # Store user query to session state history
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Pass the sentence through our advanced NLP backend model
    bot_reply = get_bot_response(user_query)

    # Render the chatbot's response bubble
    with st.chat_message("assistant"):
        st.markdown(bot_reply)
        
    # Store bot response to session state history
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})