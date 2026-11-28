"""BANKING77 data: loading, duplicate detection, train cleaning and the draft intent → department mapping."""
import os
import re

# BANKING77 is public; skip any cached (possibly expired) HF token, which makes the Hub return 401.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from .preprocessing import normalize

SEED = 42  # random_state for splits and models

# Draft for business sign-off (eda.ipynb, Section 10).
DEPARTMENTS = {
    "Cards": [
        "activate_my_card", "card_about_to_expire", "card_arrival", "card_delivery_estimate", "card_linking",
        "card_not_working", "contactless_not_working", "virtual_card_not_working", "card_acceptance", "change_pin",
        "get_physical_card", "order_physical_card", "getting_spare_card", "get_disposable_virtual_card",
        "getting_virtual_card", "disposable_card_limits", "visa_or_mastercard", "apple_pay_or_google_pay",
        "supported_cards_and_currencies",
    ],
    "Card payments & disputes": [
        "card_payment_fee_charged", "card_payment_not_recognised", "card_payment_wrong_exchange_rate",
        "declined_card_payment", "pending_card_payment", "reverted_card_payment?", "transaction_charged_twice",
        "extra_charge_on_statement", "direct_debit_payment_not_recognised", "Refund_not_showing_up", "request_refund",
    ],
    "Cash & ATM": [
        "atm_support", "cash_withdrawal_charge", "cash_withdrawal_not_recognised", "declined_cash_withdrawal",
        "pending_cash_withdrawal", "wrong_amount_of_cash_received", "wrong_exchange_rate_for_cash_withdrawal",
        "card_swallowed",
    ],
    "Transfers": [
        "beneficiary_not_allowed", "cancel_transfer", "declined_transfer", "failed_transfer", "pending_transfer",
        "receiving_money", "transfer_fee_charged", "transfer_into_account", "transfer_not_received_by_recipient",
        "transfer_timing", "balance_not_updated_after_bank_transfer",
    ],
    "Top-ups": [
        "automatic_top_up", "pending_top_up", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
        "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted", "topping_up_by_card",
        "verify_top_up", "balance_not_updated_after_cheque_or_cash_deposit",
    ],
    "FX & currencies": ["exchange_charge", "exchange_rate", "exchange_via_app", "fiat_currency_support"],
    "Account & KYC": [
        "verify_my_identity", "unable_to_verify_identity", "why_verify_identity", "verify_source_of_funds",
        "age_limit", "country_support", "edit_personal_details", "terminate_account",
    ],
    "Security & fraud": [
        "compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone", "passcode_forgotten", "pin_blocked",
    ],
}
INTENT2DEPT = {i: d for d, intents in DEPARTMENTS.items() for i in intents}


def dedup_key(text: str) -> str:
    """`preprocessing.normalize` with all remaining punctuation removed.

    Texts that differ only in case, numbers, currencies, articles or punctuation get the same key.
    (Placeholders lose their brackets, so "<number>" and a literal "number" also match.)
    """
    return " ".join(re.sub(r"[^\w\s]", "", normalize(text)).split())


def check_departments(labels: list[str]) -> None:
    """Raise if an intent is missing from DEPARTMENTS, listed twice, or not a dataset label."""
    mapped = [i for intents in DEPARTMENTS.values() for i in intents]
    if sorted(mapped) != sorted(labels):
        missing, extra = set(labels) - set(mapped), set(mapped) - set(labels)
        repeated = {i for i in mapped if mapped.count(i) > 1}
        raise ValueError(f"missing: {missing}, unknown: {extra}, listed twice: {repeated}")


def load_banking77() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Official train/test splits (columns text, label, intent, norm = dedup key, department) and the label names."""
    # The repo is script-based (unsupported by datasets>=4), so load the Hub's auto-converted parquet branch.
    ds = load_dataset("PolyAI/banking77", revision="refs/convert/parquet")
    labels = ds["train"].features["label"].names
    check_departments(labels)

    def prepare(split):
        df = split.to_pandas()
        df["intent"] = df["label"].map(dict(enumerate(labels)))
        df["norm"] = df["text"].map(dedup_key)
        df["department"] = df["intent"].map(INTENT2DEPT)
        return df

    return prepare(ds["train"]), prepare(ds["test"]), labels


def clean_train(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated `norm` values in train (keeping the first) and train rows whose `norm` also occurs in test."""
    clean = train.drop_duplicates("norm")
    return clean[~clean["norm"].isin(test["norm"])].reset_index(drop=True)


def train_val_split(clean: pd.DataFrame, val_size: float = 0.1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation split of the cleaned train data (fixed SEED); test stays untouched."""
    return train_test_split(clean, test_size=val_size, stratify=clean["label"], random_state=SEED)
