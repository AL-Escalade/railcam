"""Tests for cli argument parsing and wiring."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from railcam import cli
from railcam.cli import create_parser
from railcam.cropping import TORSO_HEIGHT_RATIO
from railcam.labeling import (
    LABEL_FONT_RATIO,
    SUBLABEL_FONT_RATIO,
    LabelLine,
    band_height,
    font_size,
)
from railcam.pose import DetectionResult, PelvisPosition, TorsoMeasurement
from railcam.processing import ProcessedPosition


class _RecordingDetector:
    """Stands in for PoseDetector, recording the model size requested."""

    def __init__(self, model_sizes: list[str], **kwargs: object) -> None:
        model_sizes.append(str(kwargs.get("model_size")))

    def __enter__(self) -> "_RecordingDetector":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _record_detector_model(monkeypatch) -> list[str]:
    """Intercept detector construction and record the model size it is given."""
    sizes: list[str] = []
    monkeypatch.setattr(cli, "PoseDetector", lambda **kwargs: _RecordingDetector(sizes, **kwargs))
    return sizes


class TestModelOption:
    def test_defaults_to_small(self):
        args = create_parser().parse_args(["video.mp4", "0", "10"])
        assert args.model == "s"

    def test_explicit_model(self):
        args = create_parser().parse_args(["video.mp4", "0", "10", "--model", "n"])
        assert args.model == "n"

    def test_all_sizes_accepted(self):
        for size in ("n", "s", "m", "l", "x"):
            args = create_parser().parse_args(["video.mp4", "0", "10", "--model", size])
            assert args.model == size

    def test_invalid_model_exits(self):
        with pytest.raises(SystemExit):
            create_parser().parse_args(["video.mp4", "0", "10", "--model", "huge"])


class TestModelWiring:
    """The parsed model size must reach the detector."""

    def test_requested_model_reaches_detector(self, monkeypatch, capsys):
        sizes = _record_detector_model(monkeypatch)
        # The run stops at the missing video, after the detector is built.
        assert cli.main(["missing.mp4", "0", "10", "--model", "n"]) == 1
        capsys.readouterr()
        assert sizes == ["n"]

    def test_default_model_reaches_detector(self, monkeypatch, capsys):
        sizes = _record_detector_model(monkeypatch)
        assert cli.main(["missing.mp4", "0", "10"]) == 1
        capsys.readouterr()
        assert sizes == ["s"]


class TestSequentialPlanning:
    """Videos are analyzed one at a time, and no analysis retains frames."""

    def _patch(self, monkeypatch):
        calls: list[str] = []
        analyses: list[cli.VideoAnalysisResult] = []

        def fake_analyze(video_input, detector):
            calls.append(video_input.path.stem)
            analysis = _analysis_for_plan()
            analyses.append(analysis)
            return analysis

        monkeypatch.setattr(cli, "analyze_video", fake_analyze)
        return calls, analyses

    def _inputs(self):
        return [
            cli.VideoInput(path=Path("a.mp4"), start_frame=0, end_frame=10),
            cli.VideoInput(path=Path("b.mp4"), start_frame=0, end_frame=10),
        ]

    def test_videos_analyzed_in_order(self, monkeypatch, capsys):
        calls, _ = self._patch(monkeypatch)

        cli.plan_videos(self._inputs(), detector=object())
        capsys.readouterr()

        assert calls == ["a", "b"]

    def test_analysis_carries_no_frames(self, monkeypatch, capsys):
        _, analyses = self._patch(monkeypatch)

        cli.plan_videos(self._inputs(), detector=object())
        capsys.readouterr()

        for analysis in analyses:
            assert not hasattr(analysis, "frames_cache")

    def test_returns_one_stream_per_video(self, monkeypatch, capsys):
        self._patch(monkeypatch)

        streams = cli.plan_videos(self._inputs(), detector=object())
        capsys.readouterr()

        assert [s.video_input.path.stem for s in streams] == ["a", "b"]

    def test_planning_reads_no_frame(self, monkeypatch, capsys):
        """Nothing is decoded until the crop stream is actually consumed."""
        self._patch(monkeypatch)
        monkeypatch.setattr(
            cli, "extract_frames", lambda *a, **k: pytest.fail("planning decoded a frame")
        )

        cli.plan_videos(self._inputs(), detector=object())
        capsys.readouterr()


def _analysis_for_plan(
    frame_count: int = 3, torso: float = 0.12, width: int = 640, height: int = 480
) -> cli.VideoAnalysisResult:
    """An analysis carrying detections but no frames, as a plan needs."""
    dets = [
        DetectionResult(
            frame_num=i,
            position=PelvisPosition(x=0.5, y=0.5, confidence=0.9),
            torso=TorsoMeasurement(height=torso, shoulder_y=0.4, hip_y=0.5, confidence=0.9),
        )
        for i in range(frame_count)
    ]
    return cli.VideoAnalysisResult(
        detections=dets,
        detections_by_frame={d.frame_num: d for d in dets},
        avg_torso_height=torso,
        fps=30.0,
        video_width=width,
        video_height=height,
        frame_count=frame_count,
    )


class TestCropPlan:
    """The geometry is computable from the analysis alone, with no pixels."""

    def test_plan_needs_no_frames(self) -> None:
        plan = cli.build_crop_plan(_analysis_for_plan(), target_torso_ratio=1 / 6)

        assert plan.output_width > 0
        assert plan.output_height > 0

    def test_scale_factor_reaches_the_target_torso_ratio(self) -> None:
        analysis = _analysis_for_plan(torso=0.12, height=480)
        plan = cli.build_crop_plan(analysis, target_torso_ratio=1 / 6)

        torso_px_in_output = 0.12 * 480 * plan.scale_factor
        assert torso_px_in_output / plan.output_height == pytest.approx(1 / 6, rel=1e-3)

    def test_zero_torso_leaves_scale_untouched(self) -> None:
        plan = cli.build_crop_plan(_analysis_for_plan(torso=0.0), target_torso_ratio=1 / 6)

        assert plan.scale_factor == 1.0

    def test_one_position_per_frame_in_order(self) -> None:
        plan = cli.build_crop_plan(_analysis_for_plan(frame_count=5), target_torso_ratio=1 / 6)

        assert [p.frame_num for p in plan.positions] == [0, 1, 2, 3, 4]

    def test_padding_flagged_when_scaled_frame_is_smaller_than_output(self) -> None:
        # A large torso forces a scale below 1, shrinking the frame under the crop
        plan = cli.build_crop_plan(_analysis_for_plan(torso=0.9), target_torso_ratio=1 / 6)

        assert plan.needs_padding is (
            plan.scaled_width < plan.output_width or plan.scaled_height < plan.output_height
        )


def _plan(decoded: int, fps: float, label_lines: tuple[LabelLine, ...] = ()) -> cli.CropPlan:
    """A crop plan with `decoded` positions."""
    return cli.CropPlan(
        output_width=40,
        output_height=60,
        scaled_width=40,
        scaled_height=60,
        scale_factor=1.0,
        needs_padding=False,
        positions=[
            ProcessedPosition(frame_num=i, x=0.5, y=0.5, interpolated=False) for i in range(decoded)
        ],
        fps=fps,
        label_lines=label_lines,
    )


def _stream(plan: cli.CropPlan, slowmo: float = 1.0) -> cli.VideoStream:
    return cli.VideoStream(
        plan=plan,
        video_input=cli.VideoInput(path=Path("v.mp4"), start_frame=0, end_frame=10, slowmo=slowmo),
        detections_by_frame={},
    )


class TestOutputDuration:
    """Durations follow the frames that exist; the plan has no other count."""

    def test_duration_uses_the_decoded_frame_count(self, capsys) -> None:
        # 60 frames @30fps = 2.00s, 50 @25fps = 2.00s; LCM(30,25) = 150
        streams = [_stream(_plan(60, 30.0)), _stream(_plan(50, 25.0))]

        output = cli.build_output_stream(streams)
        capsys.readouterr()

        assert output.total_frames == 300

    def test_shorter_video_freezes_rather_than_shortening_the_output(self, capsys) -> None:
        # 60 @30fps = 2.00s vs 30 @30fps = 1.00s; the longer one sets the length
        streams = [_stream(_plan(60, 30.0)), _stream(_plan(30, 30.0))]

        output = cli.build_output_stream(streams)
        capsys.readouterr()

        assert output.total_frames == 60


class TestSlowmoSync:
    """A slow-motion video is synchronized on its real capture rate."""

    def test_slowmo_video_syncs_like_its_real_fps(self, capsys) -> None:
        # 60 frames @30fps x2 slowmo = 60 frames @60fps real = 1.00s
        slowmo = [_stream(_plan(60, 60.0)), _stream(_plan(60, 30.0), slowmo=2.0)]
        real = [_stream(_plan(60, 60.0)), _stream(_plan(60, 60.0))]

        slowmo_output = cli.build_output_stream(slowmo)
        real_output = cli.build_output_stream(real)
        capsys.readouterr()

        assert slowmo_output.fps == real_output.fps == 60.0
        assert slowmo_output.total_frames == real_output.total_frames == 60

    def test_slowmo_shortens_the_real_duration(self, capsys) -> None:
        # 60 @30fps normal = 2.00s; 60 @30fps x2 = 1.00s and freezes after it
        streams = [_stream(_plan(60, 30.0)), _stream(_plan(60, 30.0), slowmo=2.0)]

        output = cli.build_output_stream(streams)
        printed = capsys.readouterr().out

        # LCM(30, 60) = 60fps over the 2.00s of the normal video
        assert output.fps == 60.0
        assert output.total_frames == 120
        assert "x2 slowmo" in printed
        assert "60fps real" in printed

    def test_slowmo_frames_are_each_shown_once_at_real_rate(self, capsys) -> None:
        streams = [_stream(_plan(60, 60.0)), _stream(_plan(60, 30.0), slowmo=2.0)]
        consumed: list[list[int]] = [[], []]

        def fake_frames(i: int):
            def frames(on_progress=None):
                for n in range(60):
                    consumed[i].append(n)
                    yield np.full((60, 40, 3), n, dtype=np.uint8)

            return frames

        for i, stream in enumerate(streams):
            stream.frames = fake_frames(i)  # type: ignore[method-assign]

        output = cli.build_output_stream(streams)
        rows = list(output.frames)
        capsys.readouterr()

        assert len(rows) == 60
        assert consumed[1] == list(range(60))

    def test_single_video_renders_at_real_speed(self, capsys) -> None:
        output = cli.build_output_stream([_stream(_plan(10, 30.0), slowmo=4.0)])
        capsys.readouterr()

        assert output.fps == 120.0
        assert output.total_frames == 10


def _validated(argv: list[str]) -> list[cli.VideoInput]:
    """Parse an argument list the way main does, up to the VideoInput list."""
    return cli.validate_args(create_parser().parse_args(argv))


class TestLabelOption:
    """Labels are paired with the inputs in the order they are given."""

    def test_label_reaches_the_single_video(self) -> None:
        inputs = _validated(["video.mp4", "0", "10", "--label", "Dupont"])

        assert [vi.label for vi in inputs] == ["Dupont"]

    def test_labels_pair_with_inputs_in_order(self) -> None:
        inputs = _validated(
            ["-i", "a.mp4:0:10", "-i", "b.mp4:0:10", "--label", "Dupont", "--label", "Martin"]
        )

        assert [(vi.path.stem, vi.label) for vi in inputs] == [("a", "Dupont"), ("b", "Martin")]

    def test_missing_labels_are_empty(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "-i", "b.mp4:0:10", "--label", "Dupont"])

        assert [vi.label for vi in inputs] == ["Dupont", ""]

    def test_no_label_leaves_every_input_empty(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "-i", "b.mp4:0:10"])

        assert [vi.label for vi in inputs] == ["", ""]

    def test_more_labels_than_inputs_exits_non_zero(self, capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            _validated(["-i", "a.mp4:0:10", "--label", "Dupont", "--label", "Martin"])

        assert exc.value.code != 0
        assert "2" in capsys.readouterr().err

    def test_several_labels_in_positional_mode_exits_non_zero(self, capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            _validated(["video.mp4", "0", "10", "--label", "Dupont", "--label", "Martin"])

        assert exc.value.code != 0
        assert capsys.readouterr().err != ""

    def test_label_starting_with_a_dash_uses_the_attached_form(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "--label=-Dupont"])

        assert inputs[0].label == "-Dupont"

    def test_label_may_contain_colons_and_spaces(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "--label", "Run 2: final"])

        assert inputs[0].label == "Run 2: final"


class TestSlowmoOption:
    """Slow-motion factors are paired with the inputs like labels."""

    def test_default_is_one(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "-i", "b.mp4:0:10"])

        assert [vi.slowmo for vi in inputs] == [1.0, 1.0]

    def test_reaches_the_single_video(self) -> None:
        inputs = _validated(["video.mp4", "0", "10", "--slowmo", "2"])

        assert [vi.slowmo for vi in inputs] == [2.0]

    def test_single_video_default_is_one(self) -> None:
        inputs = _validated(["video.mp4", "0", "10"])

        assert [vi.slowmo for vi in inputs] == [1.0]

    def test_pairs_with_inputs_in_order(self) -> None:
        inputs = _validated(
            ["-i", "a.mp4:0:10", "-i", "b.mp4:0:10", "--slowmo", "1", "--slowmo", "2.5"]
        )

        assert [(vi.path.stem, vi.slowmo) for vi in inputs] == [("a", 1.0), ("b", 2.5)]

    def test_missing_values_are_one(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "-i", "b.mp4:0:10", "--slowmo", "4"])

        assert [vi.slowmo for vi in inputs] == [4.0, 1.0]

    def test_more_values_than_inputs_exits_non_zero(self, capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            _validated(["-i", "a.mp4:0:10", "--slowmo", "2", "--slowmo", "4"])

        assert exc.value.code != 0
        assert "--slowmo" in capsys.readouterr().err

    def test_several_values_in_positional_mode_exits_non_zero(self, capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            _validated(["video.mp4", "0", "10", "--slowmo", "2", "--slowmo", "4"])

        assert exc.value.code != 0
        assert capsys.readouterr().err != ""

    @pytest.mark.parametrize("value", ["0", "-2", "nan", "inf", "-inf"])
    def test_non_positive_value_exits_non_zero(self, value: str, capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            _validated(["-i", "a.mp4:0:10", f"--slowmo={value}"])

        assert exc.value.code != 0
        assert "--slowmo" in capsys.readouterr().err

    @pytest.mark.parametrize("value", ["0", "nan", "inf"])
    def test_non_positive_value_in_positional_mode_exits_non_zero(self, value: str, capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            _validated(["video.mp4", "0", "10", f"--slowmo={value}"])

        assert exc.value.code != 0
        assert "--slowmo" in capsys.readouterr().err

    def test_non_numeric_value_exits_non_zero(self) -> None:
        with pytest.raises(SystemExit):
            _validated(["video.mp4", "0", "10", "--slowmo", "fast"])


class TestSublabelOption:
    """Second lines are paired with the inputs exactly like labels."""

    def test_sublabel_reaches_the_single_video(self) -> None:
        inputs = _validated(["video.mp4", "0", "10", "--label", "Zhao", "--sublabel", "4.704"])

        assert [(vi.label, vi.sublabel) for vi in inputs] == [("Zhao", "4.704")]

    def test_sublabels_pair_with_inputs_in_order(self) -> None:
        inputs = _validated(
            ["-i", "a.mp4:0:10", "-i", "b.mp4:0:10", "--sublabel", "4.704", "--sublabel", "5.120"]
        )

        assert [(vi.path.stem, vi.sublabel) for vi in inputs] == [("a", "4.704"), ("b", "5.120")]

    def test_missing_sublabels_are_empty(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "-i", "b.mp4:0:10", "--sublabel", "4.704"])

        assert [vi.sublabel for vi in inputs] == ["4.704", ""]

    def test_no_sublabel_leaves_every_input_empty(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "-i", "b.mp4:0:10", "--label", "Zhao"])

        assert [vi.sublabel for vi in inputs] == ["", ""]

    def test_sublabel_without_a_label_is_accepted(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "--sublabel", "4.704"])

        assert (inputs[0].label, inputs[0].sublabel) == ("", "4.704")

    def test_more_sublabels_than_inputs_exits_non_zero(self, capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            _validated(["-i", "a.mp4:0:10", "--sublabel", "4.704", "--sublabel", "5.120"])

        assert exc.value.code != 0
        assert "--sublabel" in capsys.readouterr().err

    def test_several_sublabels_in_positional_mode_exits_non_zero(self, capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            _validated(["video.mp4", "0", "10", "--sublabel", "4.704", "--sublabel", "5.120"])

        assert exc.value.code != 0
        assert capsys.readouterr().err != ""

    def test_sublabel_starting_with_a_dash_uses_the_attached_form(self) -> None:
        inputs = _validated(["-i", "a.mp4:0:10", "--sublabel=-0.120"])

        assert inputs[0].sublabel == "-0.120"


class TestLabelBandPlanning:
    """The band is a property of the render, shared by every video."""

    def _plan_videos(self, monkeypatch, capsys, video_inputs) -> list[cli.VideoStream]:
        monkeypatch.setattr(cli, "analyze_video", lambda vi, detector: _analysis_for_plan())
        streams = cli.plan_videos(video_inputs, detector=object())
        capsys.readouterr()
        return streams

    def test_unlabeled_render_has_no_band(self, monkeypatch, capsys) -> None:
        streams = self._plan_videos(
            monkeypatch, capsys, [cli.VideoInput(path=Path("a.mp4"), start_frame=0, end_frame=10)]
        )

        plan = streams[0].plan
        assert plan.label_lines == ()
        assert plan.frame_height == plan.output_height
        assert plan.final_size == (plan.output_width, plan.output_height)

    def test_one_label_gives_every_video_the_same_band_ratio(self, monkeypatch, capsys) -> None:
        streams = self._plan_videos(
            monkeypatch,
            capsys,
            [
                cli.VideoInput(path=Path("a.mp4"), start_frame=0, end_frame=10, label="Dupont"),
                cli.VideoInput(path=Path("b.mp4"), start_frame=0, end_frame=10),
            ],
        )

        bands = [s.plan.frame_height - s.plan.output_height for s in streams]
        ratios = [band / s.plan.output_height for band, s in zip(bands, streams)]
        assert all(band > 0 for band in bands)
        assert ratios[0] == pytest.approx(ratios[1])
        assert [s.plan.label_lines[0].text for s in streams] == ["Dupont", ""]

    def test_band_matches_the_module_ratio(self, monkeypatch, capsys) -> None:
        streams = self._plan_videos(
            monkeypatch,
            capsys,
            [cli.VideoInput(path=Path("a.mp4"), start_frame=0, end_frame=10, label="Dupont")],
        )

        plan = streams[0].plan
        assert plan.label_lines == (
            LabelLine("Dupont", font_size(plan.output_height, LABEL_FONT_RATIO)),
        )

    def test_no_sublabel_keeps_the_single_row_geometry(self, monkeypatch, capsys) -> None:
        streams = self._plan_videos(
            monkeypatch,
            capsys,
            [cli.VideoInput(path=Path("a.mp4"), start_frame=0, end_frame=10, label="Dupont")],
        )

        plan = streams[0].plan
        assert len(plan.label_lines) == 1
        assert plan.frame_height == plan.output_height + band_height(plan.label_lines)

    def test_one_sublabel_gives_every_video_two_rows(self, monkeypatch, capsys) -> None:
        streams = self._plan_videos(
            monkeypatch,
            capsys,
            [
                cli.VideoInput(
                    path=Path("a.mp4"),
                    start_frame=0,
                    end_frame=10,
                    label="Zhao",
                    sublabel="4.704",
                ),
                cli.VideoInput(path=Path("b.mp4"), start_frame=0, end_frame=10, label="Dupont"),
            ],
        )

        assert [[line.text for line in s.plan.label_lines] for s in streams] == [
            ["Zhao", "4.704"],
            ["Dupont", ""],
        ]
        sizes = [[line.size for line in s.plan.label_lines] for s in streams]
        assert sizes[0] == sizes[1]
        assert streams[0].plan.frame_height == streams[1].plan.frame_height

    def test_second_row_is_shorter_and_matches_its_module_ratio(self, monkeypatch, capsys) -> None:
        streams = self._plan_videos(
            monkeypatch,
            capsys,
            [
                cli.VideoInput(
                    path=Path("a.mp4"),
                    start_frame=0,
                    end_frame=10,
                    label="Zhao",
                    sublabel="4.704",
                )
            ],
        )

        plan = streams[0].plan
        assert plan.label_lines[1].size == font_size(plan.output_height, SUBLABEL_FONT_RATIO)
        assert plan.label_lines[1].size < plan.label_lines[0].size

    def test_sublabel_without_a_label_leaves_the_first_row_empty(self, monkeypatch, capsys) -> None:
        streams = self._plan_videos(
            monkeypatch,
            capsys,
            [cli.VideoInput(path=Path("a.mp4"), start_frame=0, end_frame=10, sublabel="4.704")],
        )

        plan = streams[0].plan
        lines = plan.label_lines
        assert [line.text for line in lines] == ["", "4.704"]
        assert all(line.size > 0 for line in lines)
        assert plan.frame_height == plan.output_height + band_height(lines)


class TestLabelBandRendering:
    """The band is appended to the image, and every size measurement sees it."""

    def _frame(self, plan: cli.CropPlan) -> np.ndarray:
        source = np.full((plan.scaled_height, plan.scaled_width, 3), 200, dtype=np.uint8)
        return cli._crop_one_frame(plan, source, plan.positions[0], None)

    def test_cropped_frame_is_taller_by_the_band_height(self) -> None:
        lines = (LabelLine("Dupont", 12),)
        plain = self._frame(_plan(1, 30.0))
        labeled = self._frame(_plan(1, 30.0, lines))

        assert labeled.shape[0] == plain.shape[0] + band_height(lines)
        assert labeled.shape[1] == plain.shape[1]

    def test_second_line_makes_the_band_taller(self) -> None:
        one_line = self._frame(_plan(1, 30.0, (LabelLine("Zhao", 12),)))
        two_lines = self._frame(_plan(1, 30.0, (LabelLine("Zhao", 12), LabelLine("4.704", 7))))

        assert two_lines.shape[0] > one_line.shape[0]

    def test_second_line_is_drawn_under_the_first(self) -> None:
        both = _plan(1, 30.0, (LabelLine("Zhao", 12), LabelLine("4.704", 7)))
        first_only = _plan(1, 30.0, (LabelLine("Zhao", 12), LabelLine("", 7)))

        drawn = np.where(self._frame(both)[both.output_height :].max(axis=(1, 2)) > 0)[0]
        first = np.where(self._frame(first_only)[first_only.output_height :].max(axis=(1, 2)) > 0)[
            0
        ]

        assert drawn.max() > first.max()

    def test_image_above_the_band_is_untouched(self) -> None:
        plan = _plan(1, 30.0, (LabelLine("Dupont", 12),))

        labeled = self._frame(plan)

        assert np.array_equal(labeled[: plan.output_height], self._frame(_plan(1, 30.0)))

    def test_band_is_drawn_before_the_output_scaling(self) -> None:
        """The band keeps its proportion of the output height at any size."""
        plan = _plan(1, 30.0, (LabelLine("Dupont", 12),))
        plan.target_height = plan.frame_height * 2

        scaled = self._frame(plan)

        assert scaled.shape[0] == plan.frame_height * 2

    def test_single_video_output_size_includes_the_band(self, capsys) -> None:
        plan = _plan(3, 30.0, (LabelLine("Dupont", 12),))

        output = cli.build_output_stream([_stream(plan)])
        capsys.readouterr()

        assert output.height == plan.frame_height

    def test_composition_row_height_follows_the_frame_height(self, capsys) -> None:
        plans = [
            _plan(3, 30.0, (LabelLine("Dupont", 12), LabelLine("4.704", 7))),
            _plan(3, 30.0, (LabelLine("", 12), LabelLine("", 7))),
        ]

        output = cli.build_output_stream([_stream(p) for p in plans])
        capsys.readouterr()

        assert output.height == max(p.frame_height for p in plans)


class TestImgszOption:
    """The detection resolution is auto by default and overridable."""

    def test_absent_by_default(self) -> None:
        args = create_parser().parse_args(["video.mp4", "0", "10"])

        assert args.imgsz is None

    def test_parsed_value(self) -> None:
        args = create_parser().parse_args(["video.mp4", "0", "10", "--imgsz", "1920"])

        assert args.imgsz == 1920

    def test_below_the_minimum_is_rejected(self, capsys) -> None:
        assert cli.main(["video.mp4", "0", "10", "--imgsz", "320"]) == 1
        assert "--imgsz" in capsys.readouterr().err


class TestFramingLimit:
    """The zoom never frames the climber so close that she leaves the crop."""

    def _analysis(self, reach: float, torso: float = 0.05):
        analysis = _analysis_for_plan(torso=torso, width=600, height=1000)
        analysis.reach_left_right = reach / 2
        analysis.reach_up = reach
        analysis.reach_down = reach
        return analysis

    def test_reach_measured_from_the_landmarks(self) -> None:
        detection = DetectionResult(
            frame_num=0,
            position=PelvisPosition(x=0.5, y=0.5, confidence=0.9),
            landmarks=[(0.7, 0.9, 0.9), (0.45, 0.2, 0.9)],
        )

        assert cli._body_reach([detection]) == pytest.approx((0.2, 0.3, 0.4))

    def test_unsure_landmarks_are_ignored(self) -> None:
        detection = DetectionResult(
            frame_num=0,
            position=PelvisPosition(x=0.5, y=0.5, confidence=0.9),
            landmarks=[(0.7, 0.9, 0.9), (0.0, 0.0, 0.01)],
        )

        assert cli._body_reach([detection]) == pytest.approx((0.2, 0.0, 0.4))

    def test_a_close_climber_caps_the_zoom(self) -> None:
        far = cli._target_torso_ratio([self._analysis(reach=0.05)], is_multi_video=False)
        close = cli._target_torso_ratio([self._analysis(reach=0.4)], is_multi_video=False)

        assert close < far

    def test_a_climber_that_fits_keeps_the_usual_target(self) -> None:
        analysis = self._analysis(reach=0.02, torso=0.05)

        target = cli._target_torso_ratio([analysis], is_multi_video=False)

        assert target == pytest.approx(TORSO_HEIGHT_RATIO)

    def test_every_video_shares_the_most_demanding_limit(self) -> None:
        roomy = self._analysis(reach=0.05)
        cramped = self._analysis(reach=0.4)

        target = cli._target_torso_ratio([roomy, cramped], is_multi_video=True)

        assert target == cli._target_torso_ratio([cramped], is_multi_video=True)
        assert target < cli._target_torso_ratio([roomy], is_multi_video=True)

    def test_the_climber_fits_the_crop_at_the_chosen_zoom(self) -> None:
        analysis = self._analysis(reach=0.4)

        plan = cli.build_crop_plan(
            analysis, cli._target_torso_ratio([analysis], is_multi_video=False)
        )

        reach_px = analysis.reach_down * analysis.video_height * plan.scale_factor
        assert reach_px < plan.output_height / 2


class TestMagnifiedCrop:
    """Zooming in reads the window straight from the source frame."""

    @staticmethod
    def _reference(plan: cli.CropPlan, frame: np.ndarray, x: int, y: int) -> np.ndarray:
        scaled = cv2.resize(frame, (plan.scaled_width, plan.scaled_height))
        padded = np.zeros((plan.output_height, plan.output_width, 3), dtype=np.uint8)
        top, left = max(0, -y), max(0, -x)
        part = scaled[max(0, y) : y + plan.output_height, max(0, x) : x + plan.output_width]
        padded[top : top + part.shape[0], left : left + part.shape[1]] = part
        return padded

    @pytest.mark.parametrize(
        ("source", "scale", "pos"),
        [
            ((120, 80), 3.3, (0.5, 0.5)),
            ((120, 80), 3.3, (0.02, 0.98)),
            ((10, 8), 3.0, (0.5, 0.5)),
            ((10, 8), 3.0, (0.1, 0.9)),
            ((15, 40), 2.0, (0.5, 0.5)),
        ],
    )
    def test_matches_scaling_the_whole_frame(self, source, scale, pos) -> None:
        height, width = source
        frame = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
        plan = _plan(1, 30.0)
        plan.scale_factor = scale
        plan.scaled_width, plan.scaled_height = int(width * scale), int(height * scale)
        plan.needs_padding = plan.scaled_width < 40 or plan.scaled_height < 60
        plan.positions = [ProcessedPosition(frame_num=0, x=pos[0], y=pos[1], interpolated=False)]

        cropped = cli._crop_one_frame(plan, frame, plan.positions[0], None)

        x = int(pos[0] * plan.scaled_width) - 20
        y = int(pos[1] * plan.scaled_height) - 30
        if not plan.needs_padding:
            x = max(0, min(x, plan.scaled_width - 40))
            y = max(0, min(y, plan.scaled_height - 60))
        difference = np.abs(cropped.astype(int) - self._reference(plan, frame, x, y))
        # warpAffine samples at 1/32 px, a few levels off cv2.resize on sharp edges
        assert difference.max() <= 4
