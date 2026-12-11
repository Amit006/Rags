"""Same sentence in English, Hindi and Telugu: how many tokens?
Uses Anthropic's count_tokens API — SAME model for all languages so the only
variable is the language itself. Shows token inflation and projected cost.

count_tokens calls are FREE. Cost shown is *projected* input cost.
Model: claude-sonnet-5-5  |  $2.00 / 1M input tokens
"""
import os
from dotenv import load_dotenv, find_dotenv
import anthropic

dotenv_path = find_dotenv(usecwd=True)
load_dotenv(dotenv_path, override=False)

api_key = os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise SystemExit(
        f"ANTHROPIC_API_KEY not found.\n"
        f"  .env searched: {dotenv_path or 'NOT FOUND'}\n"
        f"  Fix: set it in .env or: $env:ANTHROPIC_API_KEY = 'sk-ant-...'"
    )

MODEL        = "claude-sonnet-5-5"
PRICE_PER_1M = 2.00   # $ per 1M input tokens

print(f"Model : {MODEL}  |  ${PRICE_PER_1M:.2f} / 1M input tokens")
print(f"Key   : {api_key[:12]}...")
client = anthropic.Anthropic(api_key=api_key)

SENTENCES = [
    ("How long do I have to return an item?",
     "सामान लौटाने के लिए मेरे पास कितना समय है?",
     "వస్తువును తిరిగి ఇవ్వడానికి నాకు ఎంత సమయం ఉంది?"),
    ("The refund will arrive in 5 days.",
     "रिफंड 5 दिनों में आ जाएगा।",
     "రీఫండ్ 5 రోజుల్లో వస్తుంది."),
    ("Can I return something I already used?",
     "क्या मैं इस्तेमाल किया हुआ सामान लौटा सकता हूँ?",
     "నేను ఇప్పటికే వాడిన వస్తువును తిరిగి ఇవ్వవచ్చా?"),
]

def count(text: str) -> int:
    print(" text is coming :" + text)
    return client.messages.count_tokens(
        model=MODEL,
        messages=[{"role": "user", "content": text}],
    ).input_tokens

tot = [0, 0, 0]
for idx, row in enumerate(SENTENCES, 1):
    n = [count(s) for s in row]
    for i in range(3):
        tot[i] += n[i]
    print(f"\n  [{idx}] Tokens  →  EN: {n[0]}  |  HI: {n[1]}  |  TE: {n[2]}")
    print(f"      EN: {row[0]}")
    print(f"      HI: {row[1]}")
    print(f"      TE: {row[2]}")

print(f"\n{'─'*62}")
print(f"  {'TOTAL tokens':<30} {tot[0]:>5} {tot[1]:>5} {tot[2]:>5}")

en_cost  = tot[0] / 1_000_000 * PRICE_PER_1M
hi_cost  = tot[1] / 1_000_000 * PRICE_PER_1M
te_cost  = tot[2] / 1_000_000 * PRICE_PER_1M

print(f"\n  Language inflation vs English (same model, same meaning):")
print(f"    EN: {tot[0]:>4} tokens  ${en_cost:.8f}  —  baseline")
print(f"    HI: {tot[1]:>4} tokens  ${hi_cost:.8f}  —  {tot[1]/tot[0]:.1f}x more tokens,  {hi_cost/en_cost:.1f}x more cost")
print(f"    TE: {tot[2]:>4} tokens  ${te_cost:.8f}  —  {tot[2]/tot[0]:.1f}x more tokens,  {te_cost/en_cost:.1f}x more cost")

print(f"\n  At 1,000 queries / day:")
print(f"    EN: ${en_cost*1000:>8.4f} / day")
print(f"    HI: ${hi_cost*1000:>8.4f} / day  (+${(hi_cost-en_cost)*1000:.4f})")
print(f"    TE: ${te_cost*1000:>8.4f} / day  (+${(te_cost-en_cost)*1000:.4f})")
print(f"\n  count_tokens calls are FREE  →  $0.00 actual charge this run")
