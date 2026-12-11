import pytest

from ovd_calib.sqlite_store import SQLiteDetectionStore


def test_batch_order_and_metadata(tmp_path):
    records = [
        {
            "image_id": 1,
            "prompt_id": "base",
            "category_id": 2,
            "bbox": [1, 2, 3, 4],
            "score": 0.75,
            "query_index": 10,
        },
        {
            "image_id": 2,
            "prompt_id": "alternate",
            "category_id": 3,
            "bbox": [5, 6, 7, 8],
            "score": 0.60,
            "query_index": 11,
        },
        {
            "image_id": 3,
            "prompt_id": "base",
            "category_id": 2,
            "bbox": [9, 10, 11, 12],
            "score": 0.90,
            "query_index": 12,
        },
    ]
    meta = {"image_ids": [1, 2, 3], "prompt_ids": ["base", "alternate"]}
    path = tmp_path / "detections.sqlite"

    with SQLiteDetectionStore(path) as store:
        store.set_meta(meta)
        assert store.add_batch(records[:2]) == 2
        assert store.add_batch(records[2:]) == 1
        assert store.count() == 3
        assert store.get_meta() == meta
        saved = list(store.iter_detections(batch_size=2))
        assert saved == [
            {"det_id": i, **record}
            for i, record in enumerate(records)
        ]


def test_empty_store(tmp_path):
    with SQLiteDetectionStore(tmp_path / "empty.sqlite") as store:
        store.set_meta({"run": "empty"})
        assert store.count() == 0
        assert list(store.iter_detections()) == []
        assert store.get_meta() == {"run": "empty"}


def test_missing_query_index_defaults_to_minus_one(tmp_path):
    record = {
        "image_id": 1,
        "prompt_id": "base",
        "category_id": 2,
        "bbox": [1, 2, 3, 4],
        "score": 0.75,
    }

    with SQLiteDetectionStore(tmp_path / "default.sqlite") as store:
        store.add_batch([record])
        saved = list(store.iter_detections())

    assert saved[0]["query_index"] == -1


def test_invalid_batch_is_atomic(tmp_path):
    valid = {
        "image_id": 1,
        "prompt_id": "base",
        "category_id": 2,
        "bbox": [1, 2, 3, 4],
        "score": 0.75,
    }
    invalid = {**valid, "bbox": [1, 2, 3]}

    with SQLiteDetectionStore(tmp_path / "atomic.sqlite") as store:
        with pytest.raises(ValueError, match="exactly four"):
            store.add_batch([valid, invalid])
        assert store.count() == 0


def test_existing_database_is_reopened_without_overwriting(tmp_path):
    path = tmp_path / "existing.sqlite"

    with SQLiteDetectionStore(path) as store:
        store.set_meta({"marker": "keep"})

    with SQLiteDetectionStore(path) as store:
        assert store.get_meta() == {"marker": "keep"}
        assert store.count() == 0


def test_closed_store_rejects_operations(tmp_path):
    store = SQLiteDetectionStore(tmp_path / "closed.sqlite")
    store.close()

    with pytest.raises(RuntimeError, match="closed"):
        store.count()


def test_sqlite_iterator_filters_preserve_insertion_order(tmp_path):
    records = [
        {"image_id": 1, "prompt_id": "base", "category_id": 2,
         "bbox": [1, 2, 3, 4], "score": 0.75},
        {"image_id": 2, "prompt_id": "alternate", "category_id": 3,
         "bbox": [5, 6, 7, 8], "score": 0.60},
        {"image_id": 3, "prompt_id": "base", "category_id": 2,
         "bbox": [9, 10, 11, 12], "score": 0.90},
        {"image_id": 4, "prompt_id": "base", "category_id": 3,
         "bbox": [2, 3, 4, 5], "score": 0.80},
    ]

    with SQLiteDetectionStore(tmp_path / "filtered.sqlite") as store:
        store.add_batch(records)

        result = list(store.iter_detections(
            batch_size=1,
            prompt_ids=["base"],
            category_ids=[2],
            image_ids=[1, 3, 4],
        ))

        assert [row["image_id"] for row in result] == [1, 3]
        assert [row["det_id"] for row in result] == [0, 2]

        empty = list(store.iter_detections(prompt_ids=[]))
        assert empty == []

        all_rows = list(store.iter_detections(batch_size=2))
        assert [row["image_id"] for row in all_rows] == [1, 2, 3, 4]
        assert [row["det_id"] for row in all_rows] == [0, 1, 2, 3]

