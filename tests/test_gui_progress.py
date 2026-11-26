from clipfinder.gui.widgets.progress_panel import ProgressPanel


def test_visual_stage_is_hidden_unless_run_enabled(qtbot) -> None:
    panel = ProgressPanel()
    qtbot.addWidget(panel)

    assert panel.stage_labels["visual"].isHidden()

    panel.begin(visual_enabled=True)

    assert not panel.stage_labels["visual"].isHidden()


def test_stop_shows_total_analysis_duration(qtbot) -> None:
    import time

    panel = ProgressPanel()
    qtbot.addWidget(panel)
    panel.begin()
    panel._started_at = time.monotonic() - 65

    panel.stop()

    assert panel.total_duration.text() == "Total analysis time 01:05"
    assert panel.elapsed.text() == "Elapsed 01:05"


def test_new_analysis_resets_total_duration(qtbot) -> None:
    panel = ProgressPanel()
    qtbot.addWidget(panel)
    panel.begin()
    panel.stop()

    panel.begin()

    assert panel.total_duration.text() == "Total analysis time --"


def test_trends_stage_is_conditional_and_included_in_progress_weight(qtbot) -> None:
    panel = ProgressPanel()
    qtbot.addWidget(panel)

    assert panel.stage_labels["trends"].isHidden()
    panel.begin(trends_enabled=True)
    assert not panel.stage_labels["trends"].isHidden()
    panel.update_stage("trends", 100, "4 terms; 3 cached; 1 request")

    assert panel.stage_labels["trends"].text().startswith("Done:")
    assert panel.overall.value() == 12


def test_signals_stage_is_conditional(qtbot) -> None:
    panel = ProgressPanel()
    qtbot.addWidget(panel)

    assert panel.stage_labels["signals"].isHidden()
    panel.begin(signals_enabled=True)

    assert not panel.stage_labels["signals"].isHidden()
    assert not panel.signal_provider_status.isHidden()


def test_signals_provider_progress_and_prefilter_warning_persist(qtbot) -> None:
    panel = ProgressPanel()
    qtbot.addWidget(panel)
    panel.begin(signals_enabled=True)
    panel.update_stage("signals", 20, "Collecting youtube_heatmap")
    panel.update_stage("signals", 100, "Finished loudness")
    panel.update_stage("signals", 100, "Prefilter skipped 2/5 windows; retained coverage 60%")
    panel.set_warnings([{
        "stage": "signals", "level": "info",
        "message": "Prefilter skipped 2/5 windows; retained coverage 60%",
    }])
    panel.stop()

    assert "Viewer: Running" in panel.signal_provider_status.text()
    assert "Audio: Done" in panel.signal_provider_status.text()
    assert "retained coverage 60%" in panel.warning_details.toPlainText()
    assert panel.warning_banner.property("severity") == "info"


def test_stage_warning_renders_stage_and_level(qtbot) -> None:
    panel = ProgressPanel()
    qtbot.addWidget(panel)

    panel.set_warnings([{"stage": "signals", "level": "info", "message": "No chat replay was found."}])

    assert panel.warning_details.toPlainText() == "Signals [INFO]: No chat replay was found."
    assert "analysis continued" in panel.warning_banner.text()
    assert panel.warning_banner.property("severity") == "info"
    assert "#e8f4fb" in panel.warning_banner.styleSheet()


def test_analysis_warning_remains_after_worker_stops(qtbot) -> None:
    panel = ProgressPanel()
    qtbot.addWidget(panel)
    panel.begin(trends_enabled=True)
    panel.update_stage("trends", 0, "Skipped after warning: provider unavailable")

    panel.stop()
    panel.set_warnings(["Provider unavailable; baseline ranking retained."])

    assert "Analysis completed with 1 warning(s)" in panel.warning_banner.text()
    assert panel.warning_details.toPlainText() == "Provider unavailable; baseline ranking retained."
    assert "Skipped with warning" in panel.stage_labels["trends"].text()