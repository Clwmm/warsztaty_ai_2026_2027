import pandas as pd
import pytest

from banking77 import data
from banking77.data import DEPARTMENTS, INTENT2DEPT, check_departments, clean_train, dedup_key

ALL_INTENTS = [i for intents in DEPARTMENTS.values() for i in intents]


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("My top up failed", "my TOP UP failed"),
        ("My top-up failed.", "my top up failed"),
        ("Why can't I pay?!", "why cant i pay"),
        ("The card is lost", "card is lost"),
        ("I was charged £1.50", "I was charged $20"),
        ("Is 16 too young?", "is 99 too young"),
    ],
)
def test_dedup_key_merges_near_duplicates(a, b):
    assert dedup_key(a) == dedup_key(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [("top up failed", "top up pending"), ("card not working", "card not arrived")],
)
def test_dedup_key_keeps_different_texts_apart(a, b):
    assert dedup_key(a) != dedup_key(b)


@pytest.mark.parametrize("raw", ["Why is there a £1.50 top-up fee?!", "  The card… 1,000€ - lost! (again)  ", ""])
def test_dedup_key_is_clean_and_idempotent(raw):
    key = dedup_key(raw)
    assert not any(c in key for c in ".,-?!()<>'…")
    assert "  " not in key and key == key.strip()
    assert dedup_key(key) == key


def test_check_departments_accepts_real_labels():
    check_departments(list(reversed(ALL_INTENTS)))


@pytest.mark.parametrize(
    "labels",
    [ALL_INTENTS + ["brand_new_intent"], ALL_INTENTS[1:]],
    ids=["label_missing_from_departments", "unknown_intent_in_departments"],
)
def test_check_departments_rejects_mismatch(labels):
    with pytest.raises(ValueError):
        check_departments(labels)


def test_check_departments_rejects_intent_in_two_departments(monkeypatch):
    departments = {d: list(intents) for d, intents in DEPARTMENTS.items()}
    departments["Cards"].append(departments["Transfers"][0])
    monkeypatch.setattr(data, "DEPARTMENTS", departments)
    with pytest.raises(ValueError, match="listed twice"):
        check_departments(ALL_INTENTS)


def test_intent2dept_covers_77_intents():
    assert len(INTENT2DEPT) == 77
    assert set(INTENT2DEPT.values()) <= set(DEPARTMENTS)


def test_clean_train():
    train = pd.DataFrame(
        {"norm": ["a", "b", "a", "c", "d", "c"], "id": [0, 1, 2, 3, 4, 5]},
        index=[10, 11, 12, 13, 14, 15],
    )
    test = pd.DataFrame({"norm": ["d", "x"]})
    train_before, test_before = train.copy(), test.copy()

    clean = clean_train(train, test)

    assert clean["id"].tolist() == [0, 1, 3]  # first occurrence of each norm kept; "d" leaks into test
    assert clean.index.tolist() == [0, 1, 2]
    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(test, test_before)


def test_clean_train_keeps_everything_without_overlap():
    train = pd.DataFrame({"norm": ["a", "b"]})
    pd.testing.assert_frame_equal(clean_train(train, pd.DataFrame({"norm": ["z"]})), train)


def test_train_val_split_is_stratified_and_reproducible():
    clean = pd.DataFrame({"text": [f"t{i}" for i in range(100)], "label": [0] * 50 + [1] * 30 + [2] * 20})
    tr, val = data.train_val_split(clean, val_size=0.1)
    assert len(val) == 10 and sorted(val["label"].value_counts().tolist()) == [2, 3, 5]
    assert set(tr.index).isdisjoint(val.index) and len(tr) + len(val) == 100
    assert val.index.equals(data.train_val_split(clean, val_size=0.1)[1].index)
