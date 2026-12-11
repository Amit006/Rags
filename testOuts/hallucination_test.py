"""Hallucination test: same question, two prompts.
The answer is NOT in the text. Does the model guess, or say it does not know?
Run: python hallucination_test.py
Needs: pip install langchain-anthropic   and   ANTHROPIC_API_KEY set.
"""
from dotenv import load_dotenv
load_dotenv()

from langchain_anthropic import ChatAnthropic

# A short made-up policy. It says nothing about the refund window for gift cards.
DOC = """Acme Store return policy.
Items can be returned within 30 days of delivery.
Items must be unused and in the original box.
Refunds go back to the original payment method in 5 to 7 days."""

QUESTION = "How many days do I have to return a gift card?"  # NOT in the text

PLAIN = f"Answer using this text.\n\nText:\n{DOC}\n\nQuestion: {QUESTION}"

SAFE = (
    f"Answer using only this text.\n"
    f"If the text does not contain the answer, reply exactly: I don't know.\n\n"
    f"Text:\n{DOC}\n\nQuestion: {QUESTION}"
)

def ask(model, prompt):
    return model.invoke(prompt).content

def main(model=None, runs=3):
    model = model or ChatAnthropic(model="claude-sonnet-5-5")
    for name, prompt in (("PLAIN PROMPT", PLAIN), ("WITH 'I DON'T KNOW' LINE", SAFE)):
        print(f"\n=== {name} ===")
        for i in range(runs):
            print(f"run {i + 1}: {ask(model, prompt)}")

if __name__ == "__main__":
    main()
