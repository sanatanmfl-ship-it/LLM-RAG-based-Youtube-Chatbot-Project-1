
# ==========================================
# MAIN APPLICATION: YOUTUBE CHATBOT
# ==========================================

# Step 1: Importing Main Chain

from generation import main_chain


# ==========================================
# Step 2: User Query
# ==========================================

while True:

    query = input("\n Enter your query (or exit): ").strip()

    if query.lower() == "exit":
        print("\nThank you for using YouTube Chatbot!")
        break

    # ==========================================
    # Step 3: Invoking Main Chain
    # ==========================================

    response = main_chain.invoke(query)

    # ==========================================
    # Step 4: Display Final Response
    # ==========================================

    print("=" * 50)
    print("FINAL CHATBOT RESPONSE")
    print("=" * 50)

    print(response)
