"""part_d_extract.py -- Part D task 3: validated structured extraction with retry and graceful failure."""
import json
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import llm_client as lc
import mock_llm

ROLE = {"system": "system", "human": "user", "ai": "assistant"}
MAX_RETRIES = 2


class TicketRecord(BaseModel):
    """Structured record extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Extract a record from the support ticket. Reply with one JSON object only.\n{format_instructions}"),
    ("human", "{ticket}"),
]).partial(format_instructions=parser.get_format_instructions())


def to_api(messages):
    """Convert LangChain messages to API role/content dictionaries."""
    return [{"role": ROLE[m.type], "content": m.content} for m in messages]


LAST = {"text": ""}                              # raw text of the most recent model reply


def llm_function(prompt_value):
    """Plain function in the chain: prompt value -> API messages -> call_llm -> text (remembered for retries)."""
    LAST["text"] = lc.call_llm(to_api(prompt_value.to_messages()))
    return LAST["text"]


chain = prompt | llm_function | parser          # first attempt goes through the whole chain


def classify_failure(bad_text):
    """Label a first-attempt failure: unreadable ticket, chatty non-JSON, or JSON that breaks the schema."""
    if "unable to extract" in bad_text:
        return "unreadable"
    try:
        d = json.loads(bad_text)
    except ValueError:
        return "chatty_not_json"
    return "schema_urgency" if d.get("urgency") not in (1, 2, 3, 4, 5) else "schema_category"


def extract(ticket_text):
    """Return (status, attempts, record, first_failure_kind); retries up to 2 times, feeding back VALIDATION ERROR."""
    msgs = to_api(prompt.invoke({"ticket": ticket_text}).to_messages())
    first_kind = None
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            rec = chain.invoke({"ticket": ticket_text}) if attempt == 1 else parser.parse(LAST["text"])
            return ("valid" if attempt == 1 else f"valid_after_{attempt - 1}_retry"), attempt, rec, first_kind
        except OutputParserException as e:
            if attempt == 1:
                first_kind = classify_failure(LAST["text"])
            if attempt == MAX_RETRIES + 1:
                return "manual_review", attempt, None, first_kind
            msgs = msgs + [{"role": "assistant", "content": LAST["text"]},
                           {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
            LAST["text"] = lc.call_llm(msgs)
    raise RuntimeError("unreachable")


def demo_pydantic():
    """Three hand-made inputs showing coercion and ValidationError details."""
    print("\"3\" ->", TicketRecord(category="billing", urgency="3", wants_refund=False).urgency, "(converted to int)")
    for label, kw in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                      ('category="refund"', dict(category="refund", urgency=2, wants_refund=False))]:
        try:
            TicketRecord(**kw)
        except ValidationError as e:
            d = e.errors()[0]
            print(f"{label}: ValidationError field={d['loc'][0]} type={d['type']}")


def main():
    """Process all 150 tickets in file order and write outputs/ticket_extractions.jsonl."""
    demo_pydantic()
    tk = pd.read_csv("data/raw/tickets.csv")
    mock_llm.reset()
    lc.reset_stats()
    status_count, kinds, rows, valid = Counter(), Counter(), [], []
    for _, t in tk.iterrows():
        status, attempts, rec, kind = extract(t.text)
        status_count[status] += 1
        if kind:
            kinds[kind] += 1
        if rec is not None:
            valid.append(rec)
        rows.append({"ticket_id": t.ticket_id, "status": status, "attempts": attempts,
                     "record": json.loads(rec.model_dump_json()) if rec else None})
    with open("outputs/ticket_extractions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("outcomes:", dict(status_count))
    print("first-attempt failures:", sum(kinds.values()), dict(kinds))
    print("recovered rate limits:", lc.STATS["rate_limited"])
    print("valid records:", len(valid), "| wants_refund true:", sum(v.wants_refund for v in valid),
          "| null subscriber_id:", sum(v.subscriber_id is None for v in valid))


if __name__ == "__main__":
    main()
