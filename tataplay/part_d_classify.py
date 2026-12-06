"""part_d_classify.py -- Part D task 2: prompt design and few-shot classification with LangChain prompt | function | parser."""
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import llm_client as lc
import mock_llm

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a satellite TV and broadband company. "
          "Classify the customer ticket into exactly one of these labels: billing, signal, plan_change, cancellation. "
          "Respond with only the label. Do not create new labels.")


def few_shot_prompt(examples):
    """Strong prompt plus the examples in the exact 'Ticket: <text>' / 'Label: <label>' format the mock reads."""
    shots = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(examples.text, examples.label))
    return STRONG + "\n\nExamples:\n\n" + shots


def llm_function(prompt_value):
    """Plain function in the chain: turn the prompt value into API messages, call call_llm, return the text."""
    msgs = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return lc.call_llm(msgs)


def build_chain(system_text):
    """prompt | llm_function | StrOutputParser(); the system text is passed through a variable so braces are safe."""
    prompt = ChatPromptTemplate.from_messages([("system", "{system_text}"), ("human", "{ticket}")])
    return prompt.partial(system_text=system_text) | llm_function | StrOutputParser()


def run(system_text, texts):
    """Classify every text after mock_llm.reset(); return (outputs, recovered rate limits)."""
    mock_llm.reset()
    lc.reset_stats()
    chain = build_chain(system_text)
    outs = [chain.invoke({"ticket": t}).strip() for t in texts]
    return outs, lc.STATS["rate_limited"]


def main():
    """Run the three prompts on the 146 readable tickets and write outputs/ticket_classification.csv."""
    tk = pd.read_csv("data/raw/tickets.csv")
    tk = tk[tk.text.str.strip() != "..."].reset_index(drop=True)
    shots = pd.read_csv("data/raw/few_shot_examples.csv")
    res = {}
    for name, sysm in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", few_shot_prompt(shots))]:
        outs, rl = run(sysm, tk.text.tolist())
        valid = sum(o in LABELS for o in outs)
        correct = sum(o == t for o, t in zip(outs, tk.true_category))
        print(f"{name}: valid {valid}/{len(tk)} | correct {correct} ({correct / len(tk) * 100:.2f}%) | recovered rate limits {rl}")
        res[name] = outs
    out = pd.DataFrame({"ticket_id": tk.ticket_id, "true_category": tk.true_category,
                        "zero_shot": res["zero_shot"], "few_shot": res["few_shot"]})
    out.to_csv("outputs/ticket_classification.csv", index=False)
    wrong = out[out.few_shot != out.true_category].merge(tk[["ticket_id", "text"]], on="ticket_id")
    print("\nfew-shot errors:")
    for _, r in wrong.iterrows():
        print(f"  {r.ticket_id} true={r.true_category} predicted={r.few_shot} | {r.text}")


if __name__ == "__main__":
    main()
