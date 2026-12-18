"""Exercise two-pass rendering without CUDA, OpenCV, downloaded weights or FFmpeg."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.worker import process, dog_statistics


class Frame:
    shape = (100, 120, 3)

    def __init__(self, index=0):
        self.index = index

    def tobytes(self):
        return b"frame"


class Capture:
    def __init__(self, length=4):
        self.length = length
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, property_id):
        return 5 if property_id == 1 else self.length

    def read(self):
        self.index += 1
        return (True, Frame(self.index - 1)) if self.index <= self.length else (False, None)

    def release(self):
        self.released = True


def region(name=None):
    return {"box": (10, 10, 60, 80), "confidence": .9,
            "breed": {"name": name, "confidence": .8} if name else None}


def gate(frame_count, detect, display, status="ready", digest='a' * 64):
    return {"schema_version": "bark_gate_v1", "status": status, "source_sha256": digest,
            "frame_count": frame_count, "padding_seconds": "1", "bark_interval_count": int(status == "ready"),
            "bark_intervals": [], "detect_ranges": detect, "display_ranges": display}


class TrackRenderingTests(unittest.TestCase):
    def exercise(self, observations, render_length=None, track_buffer_seconds=3, presence_seconds=0, distance=False,
                 detection_gate=None, bark_presence_seconds=.5, distance_backend="pinhole",capture_visual=False):
        length = len(observations)
        render_length = length if render_length is None else render_length
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(input=root / "input.video", output=root / "result.mp4",
                                   weights=root / "dog.pt", breed_weights=root / "breed.pt",
                                   device="cuda:0", imgsz=1536, breed_imgsz=960, half=True,
                                    crop_upscale=4.0, breed_batch=4, breed_conf=.25, dog_batch=4,
                                     max_duration=300, ffmpeg="ffmpeg", track_buffer_seconds=track_buffer_seconds, distance_enabled=distance,
                                     distance_backend=distance_backend,depth_python=root/"depth-python.exe",depth_weights=root/"depth.pt",
                                     track_link_seconds=6, track_presence_seconds=presence_seconds, track_presence_ratio=0, track_clip_presence_ratio=0,
                                     track_reconnect_seconds=6)
            if detection_gate is not None:
                args.detect_ranges = root / "bark.gate.json"
                args.detect_ranges.write_text(json.dumps(detection_gate), encoding="utf-8")
                args.bark_track_presence_seconds = bark_presence_seconds
            if capture_visual:
                args.bark_observations=root/"bark.visual.jsonl";args.bark_source_sha256='a'*64
            first, second = Capture(length), Capture(render_length)
            cv2 = SimpleNamespace(CAP_PROP_FPS=1, CAP_PROP_FRAME_COUNT=2, INTER_AREA=3,
                                  FONT_HERSHEY_SIMPLEX=4, LINE_AA=5, setNumThreads=Mock(),
                                  VideoCapture=Mock(side_effect=[first, second]),
                                  resize=Mock(side_effect=lambda frame, *_args, **_kwargs: frame),
                                  rectangle=Mock(), getTextSize=Mock(return_value=((90, 10), 0)), putText=Mock())
            cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                   get_device_name=lambda _: "Test GPU",empty_cache=Mock())
            torch = SimpleNamespace(set_num_threads=Mock(), cuda=cuda)
            model_factory = Mock(side_effect=[SimpleNamespace(task="detect", names={0: "dog"}),
                                             SimpleNamespace(task="detect", names={0: "beagle", 1: "pug"})])
            encoder = SimpleNamespace(stdin=io.BytesIO(), returncode=0, wait=Mock(),
                                      poll=lambda: 0, kill=Mock())
            events = []
            mux = Mock(side_effect=lambda *a, **kw: args.output.write_bytes(b"mp4"))
            with patch.dict("sys.modules", cv2=cv2, torch=torch,
                            ultralytics=SimpleNamespace(YOLO=model_factory)), \
                    patch("backend.worker.infer_frame_batch", side_effect=lambda frames, *_args, **_kwargs: [
                        [dict(item) for item in observations[frame.index]] for frame in frames]) as infer, \
                    patch("backend.worker.subprocess.Popen", return_value=encoder), \
                    patch("backend.worker.subprocess.run", mux), \
                    patch("backend.worker.emit", side_effect=lambda **event: events.append(event)), \
                    patch("backend.depth_distance.DepthProClient") as depth_factory:
                if distance and distance_backend == "depth_pro":
                    depth=depth_factory.return_value
                    depth.metadata.return_value={"method":"apple_depth_pro","approximate":True}
                    depth.notice.return_value="Depth Pro test estimate"
                    depth.estimate.side_effect=lambda _frame, regions: [
                        {"metres":3.,"feet":3/.3048,"axial_metres":3.,"approximate":True} for _ in regions]
                    depth.frames=2;depth.total_seconds=.1;depth.peak_allocated_mib=10
                if render_length < length:
                    with self.assertRaisesRegex(ValueError, "decode ended"):
                        process(args)
                else:
                    process(args)
                if distance and distance_backend == "depth_pro":depth_factory.assert_called_once()
                else:depth_factory.assert_not_called()
            self.assertTrue(first.released and second.released)
            self.assertFalse((root / "track-observations.jsonl").exists())
            self.assertFalse((root / "silent.mp4").exists())
            if detection_gate is None:
                self.assertEqual(infer.call_count, (length + 3) // 4)  # No inference while rendering.
                return events, cv2.putText.call_args_list, mux
            inferred = [frame.index for call in infer.call_args_list for frame in call.args[0]]
            if capture_visual:
                visual=[json.loads(line) for line in args.bark_observations.read_text().splitlines()]
                return events,cv2.putText.call_args_list,mux,inferred,visual
            return events, cv2.putText.call_args_list, mux, inferred

    def test_all_frames_use_final_vote_including_first_unknown(self):
        events, draw_calls, mux = self.exercise([[region()], [region("pug")],
                                                [region("beagle")], [region("beagle")]])
        labels = [call.args[1] for call in draw_calls]
        self.assertEqual(labels, ["Dog #1"] * 8)  # Stroke + foreground.
        statistics = next(event["dog_statistics"] for event in events if "dog_statistics" in event)
        self.assertEqual(statistics, [{"dog_id": 1, "name": "Dog #1", "breed": "beagle", "votes": 2, "known_votes": 3, "observed_frames": 4}])
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual(final["tracked_dog_count"], 1)
        self.assertEqual(final["consensus_labeled_count"], 4)
        self.assertEqual(final["frames"], 4)
        mux.assert_called_once()
        statuses = [event["status"] for event in events if "status" in event]
        self.assertFalse("detecting" in statuses[statuses.index("rendering"):])

    def test_empty_video_detections_still_render_every_frame(self):
        events, draw_calls, mux = self.exercise([[], [], [], []])
        self.assertEqual(draw_calls, [])
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual(final["frames"], 4)
        self.assertEqual(final["tracked_dog_count"], 0)
        self.assertEqual(final["consensus_labeled_count"], 0)
        self.assertEqual(next(event["dog_statistics"] for event in events if "dog_statistics" in event), [])
        mux.assert_called_once()

    def test_linked_fragments_draw_one_majority_label_in_all_batches(self):
        def dog(name):
            return {**region(name), "appearance": (1.0, 0.0)}

        observations = [[dog(None)], [dog("pug")], [dog("pug")]] + [[] for _ in range(6)]
        observations += [[dog("beagle")] for _ in range(4)]
        events, draw_calls, _ = self.exercise(observations, track_buffer_seconds=1)
        self.assertEqual([call.args[1] for call in draw_calls], ["Dog #1"] * 14)
        statistics = next(event["dog_statistics"] for event in events if "dog_statistics" in event)
        self.assertEqual(statistics, [{"dog_id": 1, "name": "Dog #1", "breed": "beagle", "votes": 4, "known_votes": 6, "observed_frames": 7}])
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual(final["confirmed_tracklet_count"], 1)
        self.assertEqual(final["recovered_track_count"], 1)
        self.assertEqual(final["tracked_dog_count"], 1)
        self.assertEqual(final["consensus_labeled_count"], 7)

    def test_unconfirmed_boxes_are_not_drawn_including_earlier_frames(self):
        events, draw_calls, mux = self.exercise([[region("pug")], [], [], []])
        self.assertEqual(draw_calls, [])
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual(final["tracked_dog_count"], 0)
        self.assertEqual(final["discarded_candidate_track_count"], 1)
        mux.assert_called_once()

    def test_low_score_detection_without_track_renders_without_error(self):
        weak = region()
        weak["confidence"] = .3
        events, draw_calls, _ = self.exercise([[weak], [], [], []])
        self.assertEqual(draw_calls, [])
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual(final["candidate_track_count"], 0)

    def test_short_second_decode_fails_and_removes_spool(self):
        _, _, mux = self.exercise([[region()]] * 4, render_length=2)
        mux.assert_not_called()

    def test_statistics_ids_match_sorted_render_ids_and_deduplicate_linked_tracks(self):
        breed = {"name": "pug", "votes": 3, "known_votes": 4}
        winners = {9: {"identity_id": 9, "breed": None},
                   8: {"identity_id": 2, "breed": breed}, 2: {"identity_id": 2, "breed": breed}}
        self.assertEqual(dog_statistics(winners), [
            {"dog_id": 1, "name": "Dog #1", "breed": "pug", "votes": 3, "known_votes": 4, "observed_frames": 0},
            {"dog_id": 2, "name": "Dog #2", "breed": None, "votes": 0, "known_votes": 0, "observed_frames": 0}])

    def test_presence_rejection_removes_all_early_boxes_and_statistics(self):
        observations = [[region("beagle")]] * 3 + [[] for _ in range(17)]
        events, draw_calls, _ = self.exercise(observations, presence_seconds=3)
        self.assertEqual(draw_calls, [])
        self.assertEqual(next(event["dog_statistics"] for event in events if "dog_statistics" in event), [])
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual(final["presence_rejected_identities"], 1)
        self.assertEqual(final["presence_minimum_frames"], 15)

    def test_distance_overlay_and_notice_are_not_breed_or_tracking_inputs(self):
        observations=[[region('beagle')]]*4
        events,draw_calls,_=self.exercise(observations,distance=True)
        labels=[call.args[1] for call in draw_calls]
        dog_labels=[label for label in labels if label.startswith('Dog #')]
        self.assertEqual(len(dog_labels),8)
        self.assertTrue(all('est.' in label and ' m / ' in label and ' ft' in label for label in dog_labels))
        self.assertTrue(any('UNCALIBRATED' in label for label in labels))
        self.assertTrue(all('beagle' not in label for label in labels))
        final=next(event['performance'] for event in events if 'performance' in event)
        self.assertEqual(final['tracked_dog_count'],1)
        self.assertEqual(final['distance_estimated_boxes'],4)
        metadata=next(event['distance_estimation'] for event in events if 'distance_estimation' in event)
        self.assertTrue(metadata['approximate'])

    def test_bark_gate_infers_only_selected_frames_and_draws_only_inside_barks(self):
        observations = [[region("beagle")] for _ in range(10)]
        events, draw_calls, mux, inferred = self.exercise(observations, detection_gate=gate(10, [[2, 8]], [[4, 6]]))
        self.assertEqual(inferred, [2, 3, 4, 5, 6, 7])
        # Badge first (under the box), then the ID label stroke + foreground, per bark frame.
        self.assertEqual([call.args[1] for call in draw_calls],
            ["Possible bark | visible dogs are candidates", "Dog #1", "Dog #1"] * 2)
        statistics = next(event["dog_statistics"] for event in events if "dog_statistics" in event)
        self.assertEqual(statistics, [{"dog_id": 1, "name": "Dog #1", "breed": "beagle", "votes": 6,
                                       "known_votes": 6, "observed_frames": 6}])
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual((final["detection_scope"], final["bark_gate_status"]), ("bark_intervals", "ready"))
        self.assertEqual((final["analyzed_frames"], final["skipped_detection_frames"], final["frames"]), (6, 4, 10))
        self.assertEqual((final["bark_interval_count"], final["bark_display_frames"]), (1, 2))
        self.assertEqual(final["consensus_labeled_count"], 2)
        mux.assert_called_once()

    def test_depth_pro_runs_only_for_visible_candidates_on_unpadded_bark_frames(self):
        observations = [[region("beagle")] for _ in range(10)]
        events,draw_calls,_,_,visual=self.exercise(observations,distance=True,distance_backend="depth_pro",
            detection_gate=gate(10,[[2,8]],[[4,6]]),capture_visual=True)
        labels=[call.args[1] for call in draw_calls if call.args[1].startswith("Dog #")]
        self.assertEqual(len(labels),4)
        self.assertTrue(all("est. 3.0 m" in label for label in labels))
        self.assertEqual(sum(call.args[1]=="Depth Pro test estimate" for call in draw_calls),4)
        final=next(event['performance'] for event in events if 'performance' in event)
        self.assertEqual(final['depth_frames'],2)
        self.assertEqual(final['distance_estimated_boxes'],2)
        self.assertEqual(visual[0]['depth_method'],'apple_depth_pro_bark_frames')
        self.assertEqual([row['frame_index'] for row in visual[1:]
                          if row['observations'] and row['observations'][0].get('depth_metres')], [4,5])

    def test_gate_without_barks_never_runs_models_but_still_renders(self):
        observations = [[region("beagle")] for _ in range(8)]
        events, draw_calls, mux, inferred = self.exercise(observations, detection_gate=gate(8, [], [], status="no_barks"))
        self.assertEqual((inferred, draw_calls), ([], []))
        self.assertEqual(next(event["dog_statistics"] for event in events if "dog_statistics" in event), [])
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual((final["analyzed_frames"], final["skipped_detection_frames"], final["bark_gate_status"]),
                         (0, 8, "no_barks"))
        mux.assert_called_once()

    def test_gated_presence_is_relative_to_analyzed_bark_frames(self):
        # Six sightings at 5 fps would fail the full-clip 3-second presence rule.
        observations = [[] for _ in range(2)] + [[region("pug")] for _ in range(6)] + [[] for _ in range(12)]
        events, draw_calls, _ = self.exercise(observations, presence_seconds=3)
        self.assertEqual(draw_calls, [])
        events, draw_calls, _, _ = self.exercise(observations, presence_seconds=3,
                                                 detection_gate=gate(20, [[1, 9]], [[3, 6]]))
        self.assertEqual([call.args[1] for call in draw_calls],
            ["Possible bark | visible dogs are candidates", "Dog #1", "Dog #1"] * 3)
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual(final["presence_minimum_frames"], 3)  # ceil(5 fps * 0.5 s)
        self.assertEqual(final["presence_rejected_identities"], 0)

    def test_frame_count_mismatch_abstains_from_boxes_badges_and_statistics(self):
        observations = [[region("beagle")] for _ in range(10)]
        events, draw_calls, mux, _ = self.exercise(observations, detection_gate=gate(12, [[0, 12]], [[2, 6]]))
        self.assertEqual(draw_calls, [])
        self.assertEqual(next(event["dog_statistics"] for event in events if "dog_statistics" in event), [])
        final = next(event["performance"] for event in events if "performance" in event)
        self.assertEqual((final["bark_gate_status"], final["tracked_dog_count"]), ("frame_count_mismatch", 0))
        mux.assert_called_once()

    def test_gate_from_another_upload_is_rejected_before_decoding(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "bark.gate.json"
            path.write_text(json.dumps(gate(4, [[0, 4]], [[1, 2]], digest="b" * 64)), encoding="utf-8")
            args = SimpleNamespace(input=root / "input.video", output=root / "result.mp4", device="cuda:0",
                                   detect_ranges=path, bark_source_sha256="a" * 64)
            cv2 = SimpleNamespace(setNumThreads=Mock(), VideoCapture=Mock())
            torch = SimpleNamespace(set_num_threads=Mock(), cuda=SimpleNamespace(
                is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda _: "Test GPU"))
            with patch.dict("sys.modules", cv2=cv2, torch=torch, ultralytics=SimpleNamespace(YOLO=Mock())), \
                    patch("backend.worker.emit"):
                with self.assertRaisesRegex(ValueError, "another upload"):
                    process(args)
            cv2.VideoCapture.assert_not_called()

    def test_depth_disabled_keeps_dog_only_labels_and_zero_depth_work(self):
        events,draw_calls,_=self.exercise([[region('beagle')]]*4)
        self.assertEqual([call.args[1] for call in draw_calls],['Dog #1']*8)
        final=next(event['performance'] for event in events if 'performance' in event)
        self.assertEqual(final['depth_frames'],0)
        self.assertEqual(final['depth_seconds'],0)
        self.assertEqual(final['depth_load_seconds'],0)
        self.assertEqual(final['distance_estimated_boxes'],0)
        self.assertIsNone(next(event['distance_estimation'] for event in events if 'distance_estimation' in event))


if __name__ == "__main__":
    unittest.main()
