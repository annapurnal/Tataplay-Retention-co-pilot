"""Validated structured extraction for all support tickets."""

import json
import os
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm


class TicketRecord(BaseModel):
    """Fields extracted from a support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def convert_messages(prompt_value):
    """Convert LangChain messages to chat API message dictionaries."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": role_map.get(message.type, message.type), "content": message.content}
        for message in prompt_value.to_messages()
    ]


def demonstrate_pydantic():
    """Print Pydantic conversion and validation behavior."""
    print("Pydantic demonstrations:")
    try:
        print("urgency='3':", TicketRecord(
            subscriber_id=None,
            category="billing",
            urgency="3",
            wants_refund=False,
        ).urgency)
    except ValidationError as exc:
        print(exc)

    for label, values in (
        ("urgency=9", {"urgency": 9, "category": "billing"}),
        ("category='refund'", {"urgency": 3, "category": "refund"}),
    ):
        try:
            TicketRecord(
                subscriber_id=None,
                wants_refund=False,
                **values,
            )
        except ValidationError as exc:
            for error in exc.errors():
                print(f"{label}: field={error['loc'][0]}, type={error['type']}")


def main():
    """Process every ticket and write JSONL extraction results."""
    demonstrate_pydantic()

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\nExtract exactly the requested fields.\n"
            "{format_instructions}",
        ),
        ("human", "{ticket_text}"),
    ])
    prompt = prompt.partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv("data/raw/tickets.csv")
    os.makedirs("outputs", exist_ok=True)
    mock_llm.reset()

    counts = {
        "first_valid": 0,
        "valid_after_one": 0,
        "manual_review": 0,
        "invalid_json": 0,
        "schema_invalid": 0,
        "urgency_7": 0,
        "category_outside_list": 0,
        "wants_refund_true": 0,
        "subscriber_null": 0,
    }
    first_attempt_failures = []

    with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as output:
        for _, row in tickets.iterrows():
            ticket_id = str(row["ticket_id"])
            ticket_text = str(row["text"])
            messages = convert_messages(prompt.invoke({"ticket_text": ticket_text}))
            record = None
            status = "manual_review"
            attempts = 1

            for attempt in range(1, 4):
                attempts = attempt
                reply = call_llm(messages)
                try:
                    record = parser.parse(reply)
                    status = "valid"
                    if attempt == 1:
                        counts["first_valid"] += 1
                    elif attempt == 2:
                        counts["valid_after_one"] += 1
                    else:
                        counts["valid_after_one"] += 1
                    break
                except (OutputParserException, ValidationError, json.JSONDecodeError) as exc:
                    if attempt == 1:
                        try:
                            bad_record = json.loads(reply)
                        except json.JSONDecodeError:
                            counts["invalid_json"] += 1
                        else:
                            counts["schema_invalid"] += 1
                            if bad_record.get("urgency") == 7:
                                counts["urgency_7"] += 1
                            if bad_record.get("category") not in (
                                "billing",
                                "signal",
                                "plan_change",
                                "cancellation",
                                "other",
                            ):
                                counts["category_outside_list"] += 1
                        first_attempt_failures.append(ticket_id)

                    if attempt <= 2:
                        messages.append({"role": "assistant", "content": reply})
                        messages.append({
                            "role": "user",
                            "content": f"VALIDATION ERROR: {exc}",
                        })
                    attempts = attempt + 1

            if status == "manual_review":
                counts["manual_review"] += 1

            if record is not None:
                counts["wants_refund_true"] += int(record.wants_refund)
                counts["subscriber_null"] += int(record.subscriber_id is None)
                record_json = record.model_dump_json()
            else:
                record_json = "null"

            output.write(json.dumps({
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts,
                "record": json.loads(record_json) if record is not None else None,
            }) + "\n")

    print(json.dumps(counts, indent=2))
    print("First-attempt failures:", len(first_attempt_failures))


if __name__ == "__main__":
    main()
