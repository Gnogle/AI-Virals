from clipfinder.evaluation.metrics import aggregate_metrics, greedy_match, interval_iou, metrics_at_n, trend_impact


def test_interval_iou_edges_and_zero_length() -> None:
    assert interval_iou((0, 10), (20, 30)) == 0
    assert interval_iou((0, 10), (2, 4)) == 0.2
    assert interval_iou((1, 6), (1, 6)) == 1
    assert interval_iou((2, 2), (2, 2)) == 0


def test_greedy_matching_is_one_to_one_and_breaks_ties_by_input_order() -> None:
    predictions = [(0, 10), (0, 10), (1, 9)]
    labels = [(0, 10), (0, 10)]

    matches = greedy_match(predictions, labels, 0.5)

    assert matches == [(0, 0, 1.0), (1, 1, 1.0)]


def test_per_n_metrics_and_micro_macro_aggregation() -> None:
    video_one = metrics_at_n([(0, 10), (20, 30)], [(0, 10), (50, 60)], 2, 0.3)
    video_two = metrics_at_n([(80, 90)], [(40, 50)], 2, 0.3)
    aggregate = aggregate_metrics([video_one, video_two])

    assert video_one["hit_rate"] == 0.5
    assert video_one["precision_at_n"] == 0.5
    assert video_one["average_rank"] == 1
    assert video_one["miss_rate"] == 0.5
    assert aggregate["labeled_moments"] == 3
    assert aggregate["micro"]["hit_rate"] == 1 / 3
    assert aggregate["micro"]["precision_at_n"] == 1 / 3
    assert aggregate["macro"]["hit_rate"] == 0.25
    assert aggregate["macro"]["precision_at_n"] == 0.25


def test_trend_impact_reports_promotions_demotions_and_top_n_intrusion() -> None:
    base = [
        {"id": "a", "start_seconds": 0, "end_seconds": 10, "title": "A"},
        {"id": "c", "start_seconds": 20, "end_seconds": 30, "title": "C"},
        {"id": "d", "start_seconds": 40, "end_seconds": 50, "title": "D"},
        {"id": "b", "start_seconds": 60, "end_seconds": 70, "title": "B"},
    ]
    boosted = [
        {**base[2], "trend_terms": [{"term": "GTA 6"}]},
        {**base[3], "trend_terms": [{"term": "Unlabeled topic"}]},
        base[0], base[1],
    ]
    labels = [(0, 10), (20, 30), (40, 50)]

    impact = trend_impact(base, boosted, labels, top_n=2, threshold=0.5)

    assert impact["changed_rank_count"] == 4
    assert impact["labeled_moments_moved_up"] == 1
    assert impact["labeled_moments_moved_down"] == 2
    assert impact["unlabeled_clips_entering_top_n"][0]["clip_id"] == "b"
    assert {item["clip_id"] for item in impact["labeled_clips_falling_out_of_top_n"]} == {"a", "c"}
    assert impact["labeled_promotions"][0]["terms"] == ["GTA 6"]