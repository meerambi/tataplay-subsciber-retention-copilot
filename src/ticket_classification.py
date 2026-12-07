import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import mock_llm
from llm_client import chat

DATA_FILE = BASE_DIR / "data" / "raw" / "tickets.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def classify_ticket(ticket_text, prompt_type):

    if prompt_type == "weak":
        system_prompt = """
TICKET CLASSIFIER
Classify the customer ticket.
Return only one category:
billing, signal, plan_change, cancellation.
"""

    elif prompt_type == "zero_shot":
        system_prompt = """
TICKET CLASSIFIER

You are a Tata Play customer support ticket classifier.

Choose exactly one category:

billing: payment, recharge, refund, or billing problems.
signal: signal loss, picture, or technical reception problems.
plan_change: changing, upgrading, or downgrading a plan.
cancellation: cancelling or closing a subscription.

Return only the category name.
Do not provide explanations.
"""

    else:
        system_prompt = """
TICKET CLASSIFIER

Classify each Tata Play customer ticket into exactly one category:
billing, signal, plan_change, cancellation.

Examples:

Ticket: My recharge payment was deducted but balance was not updated.
Category: billing

Ticket: I cannot watch channels because there is no signal.
Category: signal

Ticket: I want to upgrade my current pack to a premium pack.
Category: plan_change

Ticket: Please close my Tata Play subscription permanently.
Category: cancellation

Ticket: My refund has not been credited after payment failure.
Category: billing

Ticket: The screen shows no signal even after restarting the set-top box.
Category: signal

Ticket: Please downgrade my subscription to the basic package.
Category: plan_change

Ticket: I no longer need this service. Cancel my connection.
Category: cancellation

Ticket: I was charged twice and need my money back.
Category: billing

Ticket: My channels are not showing due to a signal problem.
Category: signal

Ticket: Change my package to the family plan.
Category: plan_change

Ticket: Stop my subscription immediately.
Category: cancellation

Ticket: Recharge failed but money was deducted.
Category: billing

Return only the category name.
Do not provide explanations.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ticket_text}
    ]

    return chat(messages, max_tokens=100).strip().lower()


def main():

    df = pd.read_csv(DATA_FILE)

    print("Total tickets:", len(df))

    # Remove unreadable tickets
    df = df[
        df["text"].notna()
        & (df["text"].astype(str).str.strip() != "...")
    ].copy()

    print("Readable tickets:", len(df))

    results = []

    prompt_types = ["weak", "zero_shot", "few_shot"]

    for prompt_type in prompt_types:

        print(f"\nRunning {prompt_type} classification...")

        mock_llm.reset()

        for _, row in df.iterrows():

            try:
                prediction = classify_ticket(
                    str(row["text"]),
                    prompt_type
                )

            except Exception as error:
                print("Error:", error)
                prediction = "error"

            results.append({
                "ticket_id": row["ticket_id"],
                "subscriber_id": row["subscriber_id"],
                "text": row["text"],
                "true_category": row["true_category"],
                "prompt_type": prompt_type,
                "predicted_category": prediction
            })

    results_df = pd.DataFrame(results)

    output_file = OUTPUT_DIR / "ticket_classification.csv"
    results_df.to_csv(output_file, index=False)

    print("\nClassification completed.")
    print("Saved:", output_file)

    print("\nClassification accuracy:")

    for prompt_type in prompt_types:

        subset = results_df[
            results_df["prompt_type"] == prompt_type
        ]

        correct = (
            subset["predicted_category"]
            == subset["true_category"]
        ).sum()

        total = len(subset)

        accuracy = correct / total * 100

        print(
            f"{prompt_type}: "
            f"{correct}/{total} correct "
            f"({accuracy:.2f}%)"
        )


if __name__ == "__main__":

    mock_llm.reset()
    main()