
"""
Part E: Prompt design and few-shot ticket classification.
"""

import os
import re
import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


# Always use mock mode during assignment testing.
os.environ["LLM_MODE"] = "mock"

LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]


def find_column(df, candidates, description):
    """
    Find a dataframe column using possible column names.

    Args:
        df: Input dataframe.
        candidates: Possible column names.
        description: Description used in error messages.

    Returns:
        Matching column name.
    """
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not find {description}. "
        f"Available columns: {list(df.columns)}"
    )


def load_data():
    """
    Load ticket data and few-shot examples.

    Removes tickets containing three dots.

    Returns:
        Tickets dataframe and examples dataframe.
    """

    tickets = pd.read_csv("data/raw/tickets.csv")
    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    ticket_col = find_column(
        tickets,
        ["ticket", "ticket_text", "text", "description", "message"],
        "ticket text column"
    )

    find_column(
        tickets,
        ["ticket_id", "id"],
        "ticket ID column"
    )

    find_column(
        tickets,
        ["true_category"],
        "true_category column"
    )

    example_ticket_col = find_column(
        examples,
        ["ticket", "ticket_text", "text", "description", "message"],
        "example ticket text column"
    )

    example_label_col = find_column(
        examples,
        ["label", "category", "true_category"],
        "example label column"
    )

    # Remove unreadable tickets.
    tickets = tickets.dropna(
        subset=[ticket_col]
    ).copy()

    tickets[ticket_col] = tickets[ticket_col].astype(str)

    tickets = tickets[
        ~tickets[ticket_col].str.contains(
            r"\.\.\.",
            regex=True,
            na=False
        )
    ].copy()

    examples = examples.dropna(
        subset=[example_ticket_col, example_label_col]
    ).copy()

    if len(examples) != 13:
        raise ValueError(
            f"Expected 13 few-shot examples, found {len(examples)}"
        )

    return tickets, examples


def build_strong_prompt():
    """
    Build a detailed zero-shot classification prompt.

    Returns:
        Strong system prompt.
    """

    return """
TICKET CLASSIFIER

Role:
You are a professional customer support ticket classification assistant.

Task:
Read the customer's support ticket and classify it into exactly
one of the four allowed categories.

Allowed labels:
- billing
- signal
- plan_change
- cancellation

Instructions:
Choose the single most appropriate category based on the
customer's main issue.

Respond with only the label.
Do not provide explanations.
Do not create new labels.
Do not use any labels other than the four allowed labels.
"""


def build_few_shot_prompt(examples):
    """
    Build a few-shot prompt using 13 labelled examples.

    The Ticket and Label format is required by mock_llm.

    Args:
        examples: Dataframe containing labelled examples.

    Returns:
        Few-shot system prompt.
    """

    prompt = build_strong_prompt()

    example_ticket_col = find_column(
        examples,
        ["ticket", "ticket_text", "text", "description", "message"],
        "example ticket text column"
    )

    example_label_col = find_column(
        examples,
        ["label", "category", "true_category"],
        "example label column"
    )

    prompt += "\nExamples:\n"

    for _, row in examples.iterrows():

        ticket = str(row[example_ticket_col]).strip()
        label = str(row[example_label_col]).strip()

        if label not in LABELS:
            raise ValueError(
                f"Invalid example label: {label}"
            )

        prompt += (
            f"Ticket: {ticket}\n"
            f"Label: {label}\n"
        )

    return prompt


def your_function(prompt_value):
    """
    Convert LangChain messages and call the LLM client.

    Args:
        prompt_value: LangChain prompt value.

    Returns:
        Text returned by call_llm.
    """

    messages = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for message in prompt_value.to_messages():

        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )


def build_classifier(system_prompt):
    """
    Build the LangChain classification pipeline.

    Args:
        system_prompt: System instructions for classification.

    Returns:
        Runnable LangChain classification chain.
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    # Required pipe operator structure.
    chain = (
        prompt
        | your_function
        | StrOutputParser()
    )

    return chain


def run_classifier(chain, tickets, ticket_col):
    """
    Classify every ticket and count recovered HTTP 429 responses.

    Args:
        chain: Classification pipeline.
        tickets: Ticket dataframe.
        ticket_col: Ticket text column name.

    Returns:
        Classification results and recovered rate-limit count.
    """

    recovered_429 = 0
    original_post = mock_llm.post

    def counting_post(*args, **kwargs):
        """
        Count HTTP 429 responses from the mock API.
        """
        nonlocal recovered_429

        response = original_post(*args, **kwargs)

        if response.status_code == 429:
            recovered_429 += 1

        return response

    mock_llm.post = counting_post

    predictions = []

    try:
        for _, row in tickets.iterrows():

            prediction = chain.invoke({
                "ticket": str(row[ticket_col])
            })

            predictions.append(prediction.strip())

    finally:
        mock_llm.post = original_post

    return predictions, recovered_429


def evaluate(true_labels, predictions, prompt_name):
    """
    Calculate valid label count and classification accuracy.

    Args:
        true_labels: Actual ticket categories.
        predictions: Predicted ticket categories.
        prompt_name: Name of the prompt.

    Returns:
        Dictionary containing evaluation metrics.
    """

    valid_count = sum(
        prediction in LABELS
        for prediction in predictions
    )

    correct_count = sum(
        str(actual) == str(predicted)
        for actual, predicted in zip(true_labels, predictions)
    )

    accuracy = correct_count / len(true_labels) * 100

    results = {
        "prompt": prompt_name,
        "valid_labels": valid_count,
        "total": len(predictions),
        "correct": correct_count,
        "accuracy": accuracy
    }

    print("\n==========", prompt_name, "==========")
    print("Valid labels:", valid_count, "/", len(predictions))
    print("Correct predictions:", correct_count)
    print("Accuracy:", round(accuracy, 2), "%")

    return results


def main():
    """
    Execute weak, zero-shot and few-shot classification,
    evaluate performance and save the final CSV.
    """

    tickets, examples = load_data()

    ticket_col = find_column(
        tickets,
        ["ticket", "ticket_text", "text", "description", "message"],
        "ticket text column"
    )

    id_col = find_column(
        tickets,
        ["ticket_id", "id"],
        "ticket ID column"
    )

    true_col = find_column(
        tickets,
        ["true_category"],
        "true category column"
    )

    print("Readable tickets:", len(tickets))
    print("Few-shot examples:", len(examples))

    if len(tickets) != 146:
        raise ValueError(
            f"Expected 146 readable tickets, got {len(tickets)}"
        )

    true_labels = tickets[true_col].astype(str).tolist()

    # ----------------------------------
    # 1. WEAK PROMPT
    # ----------------------------------

    weak_prompt = (
        "TICKET CLASSIFIER. Classify the ticket."
    )

    weak_chain = build_classifier(weak_prompt)

    mock_llm.reset()

    weak_predictions, weak_retries = run_classifier(
        weak_chain,
        tickets,
        ticket_col
    )

    weak_results = evaluate(
        true_labels,
        weak_predictions,
        "WEAK PROMPT"
    )

    print("Recovered rate limits:", weak_retries)

    # ----------------------------------
    # 2. STRONG ZERO-SHOT PROMPT
    # ----------------------------------

    zero_prompt = build_strong_prompt()

    zero_chain = build_classifier(zero_prompt)

    mock_llm.reset()

    zero_predictions, zero_retries = run_classifier(
        zero_chain,
        tickets,
        ticket_col
    )

    zero_results = evaluate(
        true_labels,
        zero_predictions,
        "STRONG ZERO-SHOT"
    )

    print("Recovered rate limits:", zero_retries)

    # ----------------------------------
    # 3. FEW-SHOT PROMPT
    # ----------------------------------

    few_prompt = build_few_shot_prompt(examples)

    few_chain = build_classifier(few_prompt)

    mock_llm.reset()

    few_predictions, few_retries = run_classifier(
        few_chain,
        tickets,
        ticket_col
    )

    few_results = evaluate(
        true_labels,
        few_predictions,
        "FEW-SHOT"
    )

    print("Recovered rate limits:", few_retries)

    # ----------------------------------
    # 4. SAVE CLASSIFICATION RESULTS
    # ----------------------------------

    output = pd.DataFrame({
        "ticket_id": tickets[id_col].values,
        "true_category": true_labels,
        "zero_shot": zero_predictions,
        "few_shot": few_predictions
    })

    os.makedirs("outputs", exist_ok=True)

    output.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    print("\nSaved: outputs/ticket_classification.csv")

    # ----------------------------------
    # 5. SHOW FEW-SHOT ERRORS
    # ----------------------------------

    wrong = output[
        output["true_category"] != output["few_shot"]
    ]

    print("\n========== FEW-SHOT INCORRECT TICKETS ==========")
    print(wrong.to_string(index=False))

    print("\nNumber of incorrect tickets:", len(wrong))

    # ----------------------------------
    # 6. FINAL SUMMARY
    # ----------------------------------

    print("\n========== FINAL SUMMARY ==========")

    print(
        pd.DataFrame([
            weak_results,
            zero_results,
            few_results
        ]).to_string(index=False)
    )


if __name__ == "__main__":
    main()
